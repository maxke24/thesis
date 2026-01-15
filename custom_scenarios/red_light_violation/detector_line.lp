% Red light straight crossing
% Uses pos/10: pos(Sim, Time, Id, X, Y, A, B, C, Lane, Road)
side(S, T, R, I, I2) :-
    pos(S, T, I, X, Y, _, _, _, _, _),
    traffic_light(S, I2, A, B, C),
    R = (A*X) + (B*Y) + C.

switch(S, T2, I, STATE) :-
    side(S, T1, R1, I, I2),
    side(S, T2, R2, I, I2),
    R1 < 0, R2 >= 0, T2 = T1 + 1,
    light_state(S, T2, I2, STATE).

violation(S, T, I) :- switch(S, T, I, "red").

% Red light right turn crossing
% Line defined by two points: (-30, -55) and (-30, -63)
% Line equation: -8x + 0y - 240 = 0 (vertical line at x = -30)
red_light_right(-8, 0, -240).

side_right(S, T, R, S_ID) :-
    pos(S, T, S_ID, X, Y, _, _, _, _, _),
    red_light_right(A, B, C),
    R = (A*X) + (B*Y) + C.

switch_right(S, T2, S_ID, STATE) :-
    side_right(S, T1, R1, S_ID),
    side_right(S, T2, R2, S_ID),
    R1 < 0, R2 >= 0, T2 = T1 + 1,
    light_state(S, T2, _, STATE).

violation_right(S, T, S_ID) :- switch_right(S, T, S_ID, "red").

#show violation/3.
#show violation_right/3.