%
% ASP Rules for T-Split Red Light Violation Detection
%
% Edge Case: Vehicles making RIGHT turns are exempt from red light violations
% Vehicles making LEFT turns or going STRAIGHT must stop at red lights
%
% Facts input:
%   pos(Run, Frame, VehicleID, PixelX, PixelY, A, B, C, Lane, Road)  % pos/10
%   heading(Run, Frame, VehicleID, YawDegrees)
%   turn_direction(Run, VehicleID, "left" | "right" | "straight")
%   light_state(Run, Frame, TrafficLightID, "red" | "green" | "yellow")
%   traffic_light(Run, TrafficLightID, A, B, C)  % Line equation: Ax + By + C = 0
%

% ============================================================================
% GEOMETRIC HELPERS: Determine which side of stop line a vehicle is on
% ============================================================================

% Calculate which side of the traffic light line a vehicle is on
% The traffic light defines a line: A*X + B*Y + C = 0
% Points on one side: Ax + By + C > 0
% Points on the other side: Ax + By + C < 0
% Uses pos/10: pos(Run, Frame, VehicleID, PixelX, PixelY, A, B, C, Lane, Road)
side(Run, Frame, Side, VehicleID, TrafficLightID) :-
    pos(Run, Frame, VehicleID, PixelX, PixelY, _, _, _, _, _),
    traffic_light(Run, TrafficLightID, A, B, C),
    Side = (A * PixelX) + (B * PixelY) + C.

% ============================================================================
% CROSSING DETECTION: Did vehicle cross the stop line?
% ============================================================================

% Vehicle crosses when it moves from one side of the line to the other
% Frame2 = Frame1 + 1 (consecutive frames)
crossing(Run, Frame2, VehicleID, TrafficLightID) :-
    side(Run, Frame1, Side1, VehicleID, TrafficLightID),
    side(Run, Frame2, Side2, VehicleID, TrafficLightID),
    Frame2 = Frame1 + 1,
    Side1 < 0,   % Was on one side (negative)
    Side2 >= 0.  % Now on other side (non-negative)

% ============================================================================
% VIOLATION DETECTION: Did vehicle cross while light was red?
% ============================================================================

% Raw violation: vehicle crosses stop line while light is red
raw_violation(Run, Frame, VehicleID, TrafficLightID) :-
    crossing(Run, Frame, VehicleID, TrafficLightID),
    light_state(Run, Frame, TrafficLightID, "red").

% ============================================================================
% TURN DIRECTION EXEMPTION: Right-turn vehicles are exempt
% ============================================================================

% Vehicle making a RIGHT turn is exempt from the violation
exempt_right_turn(Run, VehicleID) :-
    turn_direction(Run, VehicleID, "right").

% ============================================================================
% FINAL VIOLATION: Account for right-turn exemption
% ============================================================================

% A violation is only recorded if:
% 1. Vehicle crossed on red AND
% 2. Vehicle is NOT making a right turn (or is making left/straight)
violation(Run, Frame, VehicleID, TrafficLightID) :-
    raw_violation(Run, Frame, VehicleID, TrafficLightID),
    not exempt_right_turn(Run, VehicleID).

% ============================================================================
% SHOW STATEMENTS: Output predicates for Clingo
% ============================================================================

% Show all violations (vehicles that ran the red light and were NOT turning right)
#show violation/4.

% Show for debugging: which vehicles are exempt
#show exempt_right_turn/2.

% Show for debugging: all crossings (before exemption is applied)
#show raw_violation/4.

% Show turn directions for verification
#show turn_direction/3.
