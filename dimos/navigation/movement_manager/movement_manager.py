# Copyright 2026 Dimensional Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
MovementManager: click-to-goal relay + teleop/nav velocity mux.

NOTE: this should be majorly updated/reworked when mustafa's trajectory controller lands
"""

from __future__ import annotations

import math
import threading
import time
from typing import Any

from dimos_lcm.std_msgs import Bool  # type: ignore[import-untyped]
from reactivex.disposable import Disposable

from dimos.core.core import rpc
from dimos.core.module import Module, ModuleConfig
from dimos.core.stream import In, Out
from dimos.msgs.geometry_msgs.PointStamped import PointStamped
from dimos.msgs.geometry_msgs.Twist import Twist
from dimos.msgs.geometry_msgs.Vector3 import Vector3
from dimos.utils.logging_config import setup_logger

logger = setup_logger()

# without this you can (basically) click into infinity in rerun (not good for the planner)
MAX_CLICK_HORIZONTAL_M = 500.0
MAX_CLICK_VERTICAL_M = 50.0


class MovementManagerConfig(ModuleConfig):
    tele_cooldown_sec: float = 1.0
    tele_cmd_vel_scaling: Twist = Twist(Vector3(1, 1, 1), Vector3(1, 1, 1))


class MovementManager(Module):
    """Combine tele_cmd_vel (keyboard controls) and nav_cmd_vel in a sane way, output cmd_vel"""

    config: MovementManagerConfig

    clicked_point: In[PointStamped]
    nav_cmd_vel: In[Twist]
    tele_cmd_vel: In[Twist]
    # Added 2026-07-15 for drone-room-mapper's AgenticFrontierSelector
    # safety monitor. tele_cmd_vel (see _on_teleop) always calls
    # _cancel_goal(), which broadcasts stop_movement=True -- consumers
    # like WavefrontFrontierExplorer treat that as "a human took over,
    # abort the whole autonomous session", not just "cancel the current
    # goal". That's the right behavior for an actual human/teleop client
    # or an LLM-driven direct-move skill (both ARE meant to take over
    # indefinitely), but wrong for an automated in-process safety check
    # that wants to make a quick correction and then keep exploring
    # autonomously. silent_cmd_vel claims the same teleop-priority window
    # as tele_cmd_vel (so nav_cmd_vel is suppressed) WITHOUT calling
    # _cancel_goal() -- no stop_movement broadcast, no NaN goal
    # cancellation, so nothing downstream mistakes this for a human
    # override. Originally named silent_stop and only ever carried a
    # Bool (always publishing zero velocity) -- generalized the same day
    # to carry a real Twist instead, so a caller can command an actual
    # reactive maneuver (e.g. backing away from a hazard) without
    # aborting whatever autonomous session is running, not just halt in
    # place. Optional (subscribed only if wired, same pattern as
    # goal_reached/explore_cmd elsewhere in this codebase) -- existing
    # blueprints that don't wire a publisher are unaffected.
    silent_cmd_vel: In[Twist]

    goal: Out[PointStamped]
    way_point: Out[PointStamped]
    cmd_vel: Out[Twist]
    stop_movement: Out[Bool]

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._lock = threading.Lock()
        self._teleop_active = False
        self._last_teleop_time = 0.0

    @rpc
    def start(self) -> None:
        super().start()
        self.register_disposable(Disposable(self.clicked_point.subscribe(self._on_click)))
        self.register_disposable(Disposable(self.nav_cmd_vel.subscribe(self._on_nav)))
        self.register_disposable(Disposable(self.tele_cmd_vel.subscribe(self._on_teleop)))
        if self.silent_cmd_vel.transport is not None:
            self.register_disposable(
                Disposable(self.silent_cmd_vel.subscribe(self._on_silent_cmd_vel))
            )

    @rpc
    def stop(self) -> None:
        with self._lock:
            self._teleop_active = False
        super().stop()

    def _on_click(self, msg: PointStamped) -> None:
        if not all(math.isfinite(v) for v in (msg.x, msg.y, msg.z)):
            logger.warning("Ignored invalid click", x=msg.x, y=msg.y, z=msg.z)
            return
        if (
            abs(msg.x) > MAX_CLICK_HORIZONTAL_M
            or abs(msg.y) > MAX_CLICK_HORIZONTAL_M
            or abs(msg.z) > MAX_CLICK_VERTICAL_M
        ):
            logger.warning("Ignored out-of-range click", x=msg.x, y=msg.y, z=msg.z)
            return

        logger.debug("Goal", x=round(msg.x, 1), y=round(msg.y, 1), z=round(msg.z, 1))
        self.way_point.publish(msg)
        self.goal.publish(msg)

    def _cancel_goal(self) -> None:
        self.stop_movement.publish(Bool(data=True))
        # NOTE: this NaN goal is more of a safety fallback.
        # It can be REALLY bad if a robot is supposed to stop moving but wont
        # we should probably think a more robust/strict requirement on planners
        cancel = PointStamped(
            ts=time.time(), frame_id="map", x=float("nan"), y=float("nan"), z=float("nan")
        )
        self.way_point.publish(cancel)
        self.goal.publish(cancel)
        logger.debug("Navigation cancelled — waiting for new goal")

    def _on_nav(self, msg: Twist) -> None:
        with self._lock:
            if self._teleop_active:
                # check if cooldown has expired
                elapsed = time.monotonic() - self._last_teleop_time
                if elapsed < self.config.tele_cooldown_sec:
                    return
                self._teleop_active = False
            self.cmd_vel.publish(msg)

    def _on_silent_cmd_vel(self, msg: Twist) -> None:
        """Like _on_teleop's priority claim (suppresses nav_cmd_vel so this
        command actually takes effect) but deliberately WITHOUT
        _cancel_goal() -- see silent_cmd_vel's declaration above for why.
        Publishes msg as-is (no tele_cmd_vel_scaling applied -- this isn't
        a human/keyboard input, callers are expected to already send
        exactly the velocity they want)."""
        with self._lock:
            self._teleop_active = True
            self._last_teleop_time = time.monotonic()
        self.cmd_vel.publish(msg)

    def _on_teleop(self, msg: Twist) -> None:
        with self._lock:
            self._teleop_active = True
            self._last_teleop_time = time.monotonic()

        self._cancel_goal()

        scale = self.config.tele_cmd_vel_scaling
        scaled = Twist(
            linear=Vector3(
                msg.linear.x * scale.linear.x,
                msg.linear.y * scale.linear.y,
                msg.linear.z * scale.linear.z,
            ),
            angular=Vector3(
                msg.angular.x * scale.angular.x,
                msg.angular.y * scale.angular.y,
                msg.angular.z * scale.angular.z,
            ),
        )
        self.cmd_vel.publish(scaled)
