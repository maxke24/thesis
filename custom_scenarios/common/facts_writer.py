"""
Standardized facts writer for LP files.

This module provides a unified interface for writing ASP facts to LP files
across all scenarios, ensuring consistent fact structure and formatting.
"""

from contextlib import contextmanager
from typing import Optional, Tuple, Any
import logging

logger = logging.getLogger(__name__)


class FactsWriter:
    """
    Manages writing Answer Set Programming (ASP) facts to LP files.

    Provides methods for common fact types and context manager support
    for automatic file handling.

    Example:
        with FactsWriter("facts_0.lp") as writer:
            writer.write_position(run=0, tick=100, car_id=1, x=150, y=200)
            writer.write_traffic_light(run=0, light_id=9, coeff_a=1.0, coeff_b=2.0, coeff_c=3.0)
            writer.write_custom("custom_fact(arg1, arg2)")
    """

    def __init__(self, file_path: str, buffering: int = 1):
        """
        Initialize the FactsWriter.

        Args:
            file_path: Path where the LP file will be written
            buffering: File buffering mode (1 = line buffering, default)
        """
        self.file_path = file_path
        self.buffering = buffering
        self.file = None

    def __enter__(self):
        """Enter context manager."""
        self.file = open(self.file_path, 'w', buffering=self.buffering)
        logger.debug(f"Opened facts file for writing: {self.file_path}")
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Exit context manager."""
        if self.file:
            self.file.close()
            logger.debug(f"Closed facts file: {self.file_path}")
        return False

    def write_custom(self, fact: str) -> None:
        """
        Write a custom fact to the file.

        Args:
            fact: ASP fact string (should end with '.' if complete)

        Example:
            writer.write_custom("vehicle(1, 100, 50, 0)")
        """
        if not fact.endswith('.'):
            fact = fact + '.'
        self.file.write(fact + '\n')

    def write_position(
        self,
        run: int,
        tick: int,
        car_id: int,
        x: float,
        y: float,
        coeff_a: float = float('nan'),
        coeff_b: float = float('nan'),
        coeff_c: float = float('nan'),
        lane: str = "_",
        road: str = "_"
    ) -> None:
        """
        Write a standardized vehicle position fact.

        Format: pos(simulation, time, id, x, y, coeff_a, coeff_b, coeff_c, lane, road)

        This generates a pos/10 predicate matching the schema described in the thesis:
        pos(Simulation, Time, VehicleID, X, Y, A, B, C, Lane, Road)

        Args:
            run: Simulation/run index
            tick: Simulation tick/frame number
            car_id: Vehicle ID
            x: X coordinate (image pixel or world coordinate)
            y: Y coordinate (image pixel or world coordinate)
            coeff_a: Line coefficient A for front edge (default: NaN if not available)
            coeff_b: Line coefficient B for front edge (default: NaN if not available)
            coeff_c: Line coefficient C for front edge (default: NaN if not available)
            lane: Lane identifier (default: "_" as anonymous variable)
            road: Road identifier (default: "_" as anonymous variable)

        Example:
            writer.write_position(run=0, tick=100, car_id=1, x=150, y=200)
            writer.write_position(
                run=0, tick=100, car_id=1, x=150, y=200,
                coeff_a=1.0, coeff_b=2.0, coeff_c=3.0,
                lane="lane1", road="road1"
            )
        """
        fact = f"pos({run},{tick},{car_id},{x},{y},{coeff_a},{coeff_b},{coeff_c},{lane},{road})"
        self.write_custom(fact)

    def write_traffic_light(
        self,
        run: int,
        light_id: int,
        coeff_a: float,
        coeff_b: float,
        coeff_c: float
    ) -> None:
        """
        Write a traffic light stop line fact (line coefficients).

        Format: traffic_light(run, light_id, coeff_a, coeff_b, coeff_c)

        Args:
            run: Run index
            light_id: Traffic light ID
            coeff_a: Line coefficient A (from two-point projection)
            coeff_b: Line coefficient B
            coeff_c: Line coefficient C

        Example:
            writer.write_traffic_light(
                run=0, light_id=9,
                coeff_a=1.0, coeff_b=2.0, coeff_c=3.0
            )
        """
        fact = f"traffic_light({run},{light_id},{coeff_a},{coeff_b},{coeff_c})"
        self.write_custom(fact)

    def write_light_state(
        self,
        run: int,
        tick: int,
        light_id: int,
        state: str
    ) -> None:
        """
        Write a traffic light state fact.

        Format: light_state(run, tick, light_id, "state")

        Args:
            run: Run index
            tick: Simulation tick/frame number
            light_id: Traffic light ID
            state: State as string ('red', 'green', 'yellow', etc.)

        Example:
            writer.write_light_state(run=0, tick=100, light_id=9, state='red')
        """
        fact = f'light_state({run},{tick},{light_id},"{state.lower()}")'
        self.write_custom(fact)

    def write_line(
        self,
        run: int,
        coeff_a: float,
        coeff_b: float,
        coeff_c: float
    ) -> None:
        """
        Write a lane marking line fact (used in lane crossing scenarios).

        Format: line(run, coeff_a, coeff_b, coeff_c)

        Args:
            run: Run index
            coeff_a: Line coefficient A
            coeff_b: Line coefficient B
            coeff_c: Line coefficient C

        Example:
            writer.write_line(run=0, coeff_a=1.0, coeff_b=2.0, coeff_c=3.0)
        """
        fact = f"line({run},{coeff_a},{coeff_b},{coeff_c})"
        self.write_custom(fact)

    def write_vehicle(
        self,
        vehicle_id: int,
        x: float,
        y: float,
        frame: int
    ) -> None:
        """
        Write a simple vehicle fact with position and frame.

        Args:
            vehicle_id: Vehicle ID
            x: X coordinate
            y: Y coordinate
            frame: Frame number

        Example:
            writer.write_vehicle(vehicle_id=1, x=100.5, y=50.2, frame=0)
        """
        fact = f"vehicle({vehicle_id},{x},{y},{frame})"
        self.write_custom(fact)

    def write_projection_debug(
        self,
        vehicle_id: int,
        status: str,
        reason: str
    ) -> None:
        """
        Write a projection debug fact for failed projections.

        Args:
            vehicle_id: Vehicle ID
            status: Status code ('clipped', 'behind_camera', etc.)
            reason: Explanation of why projection failed

        Example:
            writer.write_projection_debug(vehicle_id=1, status='behind_camera', reason='vehicle behind camera plane')
        """
        fact = f'proj_debug({vehicle_id},"{status}","{reason}")'
        self.write_custom(fact)

    def write_fact(self, predicate: str, *args: Any) -> None:
        """
        Write a fact with given predicate and arguments.

        Automatically formats arguments and adds the period.

        Args:
            predicate: Name of the predicate
            *args: Variable number of arguments

        Example:
            writer.write_fact('vehicle', 1, 100, 50, 0)
            # Outputs: vehicle(1,100,50,0).
        """
        args_str = ','.join(str(arg) for arg in args)
        fact = f"{predicate}({args_str})"
        self.write_custom(fact)


@contextmanager
def facts_writer(file_path: str, buffering: int = 1):
    """
    Context manager for creating and managing a FactsWriter.

    Args:
        file_path: Path where the LP file will be written
        buffering: File buffering mode (1 = line buffering, default)

    Example:
        with facts_writer("facts_0.lp") as writer:
            writer.write_position(run=0, tick=100, car_id=1, x=150, y=200)

    Yields:
        FactsWriter: Initialized facts writer instance
    """
    writer = FactsWriter(file_path, buffering)
    with writer:
        yield writer
