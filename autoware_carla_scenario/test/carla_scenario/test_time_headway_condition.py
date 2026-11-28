"""Time headway: the measure itself, and the two cases it differs from TTC in.

Headway is ``range / own speed``.  What makes it worth having beside
:class:`TimeToCollisionCondition` is that it is defined when TTC is not -- a
steady gap -- and undefined where TTC happens to be defined, at standstill.
Both of those are tested here, because either one silently wrong turns a
following-distance assertion into one that never fires.
"""

from __future__ import annotations

import math
from unittest.mock import MagicMock

import typesafe_carla.carla as carla
import pytest

from autoware_carla_scenario import (
    ComparisonRule,
    TimeHeadwayCondition,
    TimeToCollisionCondition,
)


def _actor(
    role: str,
    position: tuple[float, float, float],
    velocity: tuple[float, float, float] = (0.0, 0.0, 0.0),
    forward: tuple[float, float, float] = (1.0, 0.0, 0.0),
) -> MagicMock:
    actor = MagicMock()
    actor.attributes = {"role_name": role}
    actor.get_location.return_value = carla.Location(*position)
    actor.get_velocity.return_value = carla.Vector3D(*velocity)
    actor.get_transform.return_value.get_forward_vector.return_value = carla.Vector3D(
        *forward
    )
    return actor


def _world(*actors: MagicMock) -> MagicMock:
    world = MagicMock()
    world.get_actors.return_value = list(actors)
    return world


class TestMeasurement:
    def test_headway_is_the_gap_divided_by_the_follower_speed(self) -> None:
        condition = TimeHeadwayCondition(
            source="Ego",
            target="npc1",
            value=2.0,
            rule=ComparisonRule.LESS_THAN,
            label="tailgating",
        )
        # 20 m ahead at 10 m/s -> 2.0 s, which is not < 2.0.
        world = _world(
            _actor("Ego", (0, 0, 0), velocity=(10.0, 0.0, 0.0)),
            _actor("npc1", (20, 0, 0)),
        )
        assert condition.check(world, 1.0) is None

        # 15 m ahead at 10 m/s -> 1.5 s.
        world = _world(
            _actor("Ego", (0, 0, 0), velocity=(10.0, 0.0, 0.0)),
            _actor("npc1", (15, 0, 0)),
        )
        result = condition.check(world, 1.0)
        assert result is not None
        assert result.passed
        assert "1.50 s" in result.message

    def test_height_is_ignored(self) -> None:
        """Two cars on a slope are not further apart because of the z gap."""
        condition = TimeHeadwayCondition(
            source="Ego", target="npc1", value=1.1, label="headway"
        )
        world = _world(
            _actor("Ego", (0, 0, 0), velocity=(10.0, 0.0, 0.0)),
            _actor("npc1", (10, 0, 100)),
        )
        result = condition.check(world, 0.0)
        assert result is not None
        assert "1.00 s" in result.message


class TestAheadOnly:
    def test_a_target_behind_the_follower_has_no_headway(self) -> None:
        """Otherwise a tailgating rule fires the moment the follower overtakes.

        An unsigned range gives a car 10 m behind a follower doing 10 m/s a
        headway of 1 s, which reads as tailgating a vehicle that is no longer
        in front of it.
        """
        condition = TimeHeadwayCondition(
            source="Ego",
            target="npc1",
            value=2.0,
            rule=ComparisonRule.LESS_THAN,
            label="tailgating",
        )
        world = _world(
            _actor("Ego", (0, 0, 0), velocity=(10.0, 0.0, 0.0)),
            _actor("npc1", (-10, 0, 0)),
        )
        assert condition.check(world, 1.0) is None

    def test_a_target_abeam_has_no_headway(self) -> None:
        condition = TimeHeadwayCondition(
            source="Ego",
            target="npc1",
            value=2.0,
            rule=ComparisonRule.LESS_THAN,
            label="tailgating",
        )
        world = _world(
            _actor("Ego", (0, 0, 0), velocity=(10.0, 0.0, 0.0)),
            _actor("npc1", (0, 5, 0)),
        )
        assert condition.check(world, 1.0) is None

    def test_only_the_distance_along_the_travel_direction_counts(self) -> None:
        """A target off to one side is nearer in front than it is away."""
        condition = TimeHeadwayCondition(
            source="Ego",
            target="npc1",
            value=1.1,
            rule=ComparisonRule.LESS_THAN,
            label="headway",
        )
        # 10 m ahead and 10 m to the side: the straight-line range is 14.1 m,
        # which at 10 m/s would be 1.41 s and would not fire.
        world = _world(
            _actor("Ego", (0, 0, 0), velocity=(10.0, 0.0, 0.0)),
            _actor("npc1", (10, 10, 0)),
        )
        result = condition.check(world, 1.0)
        assert result is not None
        assert "1.00 s" in result.message

    def test_the_direction_is_the_travel_direction_not_the_world_axis(self) -> None:
        condition = TimeHeadwayCondition(
            source="Ego",
            target="npc1",
            value=2.1,
            rule=ComparisonRule.LESS_THAN,
            label="headway",
        )
        # Driving south; the target is south of the follower.
        world = _world(
            _actor("Ego", (0, 0, 0), velocity=(0.0, 10.0, 0.0)),
            _actor("npc1", (0, 20, 0)),
        )
        result = condition.check(world, 1.0)
        assert result is not None
        assert "2.00 s" in result.message


class TestDifferenceFromTimeToCollision:
    def test_a_steady_gap_has_a_headway_but_no_time_to_collision(self) -> None:
        """The case headway exists for: both moving, the gap not closing."""
        world = _world(
            _actor("Ego", (0, 0, 0), velocity=(10.0, 0.0, 0.0)),
            _actor("npc1", (15, 0, 0), velocity=(10.0, 0.0, 0.0)),
        )

        headway = TimeHeadwayCondition(
            source="Ego",
            target="npc1",
            value=2.0,
            rule=ComparisonRule.LESS_THAN,
            label="headway",
        )
        ttc = TimeToCollisionCondition(
            source="Ego",
            target="npc1",
            value=2.0,
            rule=ComparisonRule.LESS_THAN,
            label="ttc",
        )

        assert headway.check(world, 0.0) is not None
        assert ttc.check(world, 0.0) is None

    def test_a_stopped_follower_has_no_headway(self) -> None:
        """Undefined, not infinite: a `less than` rule must not read as false.

        Reporting an unbounded value would appear in a report as "the ego is
        keeping its distance", when the truth is that the question does not
        apply to a stationary car.
        """
        condition = TimeHeadwayCondition(
            source="Ego",
            target="npc1",
            value=2.0,
            rule=ComparisonRule.GREATER_THAN,
            label="headway",
        )
        world = _world(
            _actor("Ego", (0, 0, 0), velocity=(0.0, 0.0, 0.0)),
            _actor("npc1", (15, 0, 0)),
        )
        assert condition.check(world, 0.0) is None

    @pytest.mark.parametrize("noise", [(0.01, 0.0, 0.0), (-0.01, 0.0, 0.0)])
    def test_velocity_noise_at_rest_is_a_standstill(
        self, noise: tuple[float, float, float]
    ) -> None:
        """CARLA reports a few cm/s for a car at rest (#2639).

        Taken as motion, 0.01 m/s gives a leader 10 m ahead a headway of
        1000 s, and -0.01 m/s puts a leader in front behind the follower.
        A standstill is the framework's (StandstillCondition's 0.1 m/s).
        """
        for rule in (ComparisonRule.GREATER_THAN, ComparisonRule.LESS_THAN):
            condition = TimeHeadwayCondition(
                source="Ego", target="npc1", value=3.0, rule=rule, label="headway"
            )
            world = _world(
                _actor("Ego", (0, 0, 0), velocity=noise),
                _actor("npc1", (10, 0, 0)),
            )
            assert condition.check(world, 0.0) is None

    def test_a_slow_follower_looks_along_its_heading(self) -> None:
        """Creeping at 0.5 m/s, the velocity's direction is not the road's.

        The follower faces +x, its velocity points mostly sideways; the
        leader 10 m in front is 10 m ahead (20 s), not the 6 m (12 s) the
        velocity's direction reads.
        """
        condition = TimeHeadwayCondition(
            source="Ego",
            target="npc1",
            value=15.0,
            rule=ComparisonRule.GREATER_THAN,
            label="headway",
        )
        world = _world(
            _actor("Ego", (0, 0, 0), velocity=(0.3, 0.4, 0.0)),
            _actor("npc1", (10, 0, 0)),
        )
        result = condition.check(world, 0.0)
        assert result is not None
        assert "20.00 s" in result.message

    def test_a_slow_reversing_follower_looks_behind_it(self) -> None:
        """The heading, pointed the way the follower goes: reversing, the
        car in front of its bonnet is not ahead of it."""
        condition = TimeHeadwayCondition(
            source="Ego", target="npc1", value=100.0, label="headway"
        )
        world = _world(
            _actor("Ego", (0, 0, 0), velocity=(-0.5, 0.0, 0.0)),
            _actor("npc1", (10, 0, 0)),
        )
        assert condition.check(world, 0.0) is None
        world = _world(
            _actor("Ego", (0, 0, 0), velocity=(-0.5, 0.0, 0.0)),
            _actor("npc1", (-10, 0, 0)),
        )
        result = condition.check(world, 0.0)
        assert result is not None
        assert "20.00 s" in result.message


class TestGuards:
    def test_a_missing_target_yields_no_verdict(self) -> None:
        condition = TimeHeadwayCondition(
            source="Ego", target="npc1", value=2.0, label="headway"
        )
        world = _world(_actor("Ego", (0, 0, 0), velocity=(10.0, 0.0, 0.0)))
        assert condition.check(world, 0.0) is None

    def test_a_negative_tolerance_is_refused_at_construction(self) -> None:
        with pytest.raises(ValueError, match="tolerance"):
            TimeHeadwayCondition(
                source="Ego", target="npc1", value=2.0, tolerance=-1.0, label="a"
            )


class TestDetails:
    def test_details_name_both_entities(self) -> None:
        condition = TimeHeadwayCondition(
            source="Ego",
            target="npc1",
            value=2.0,
            rule=ComparisonRule.LESS_THAN,
            label="headway",
        )
        details = condition.get_details()
        assert details["source"] == "Ego"
        assert details["target"] == "npc1"
        assert details["rule"] == "LESS_THAN"
        assert math.isclose(details["value"], 2.0)
