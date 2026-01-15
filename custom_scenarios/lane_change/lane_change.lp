side(Sim, Time, Sign, Id) :- 
    pos(Sim, Time, Id, X, Y, A, B, C, _, _),
    line(Sim, A, B, C),
    Sign = (A*X) + (B*Y) + C.

violation(Sim, Time2, Id) :- 
    side(Sim, Time1, Sign1, Id), 
    side(Sim, Time2, Sign2, Id), 
    Sign1 < 0, Sign2 >= 0, 
    Time2 = Time1 + 1.

#show violation/3.

side(Sim, Time, Sign, Id, Id2) :- 
    pos(Sim, Time, Id, X, Y, A, B, C, _, _),
    traffic_light(Sim, Id2, A, B, C), 
    Sign = (A*X) + (B*Y) + C.

switch(Sim, Time2, Id, State) :- 
    side(Sim, Time1, Sign1, Id, Id2), 
    side(Sim, Time2, Sign2, Id, Id2), 
    Sign1 < 0, Sign2 >= 0, Time2 = Time1 + 1, 
    light_state(Sim, Time2, Id2, State).

violation(Sim, Time, Id) :- switch(Sim, Time, Id, "red").

#show violation/3.

side(Sim, Time, Sign, Id, Id2) :- 
    pos(Sim, Time, Id, X, Y, A, B, C, _, _),
    pos(Sim, Time, Id2, X2, Y2, A2, B2, C2, _, _),
    Id != Id2,
    Sign = (A*X2) + (B*Y2) + C.

violation(Sim, Time2, Id) :- 
    side(Sim, Time1, Sign1, Id, Id2), 
    side(Sim, Time2, Sign2, Id, Id2), 
    Sign1 > 0, Sign2 > 0, 
    Time2 = Time1 + 1.

#show violation/3.

buslane(Sim, Lane, Road) :- lane(Sim, Lane, Road, "bus").

side(Sim, Time, Sign, Id, Id2) :-
    pos(Sim, Time, Id, X, Y, A, B, C, Lane, Road),
    pos(Sim, Time, Id2, X2, Y2, A2, B2, C2, Lane2, Road),
    Id != Id2,
    Lane = Lane2 + 1,
    not buslane(Sim, Lane, Road),
    not buslane(Sim, Lane2, Road),
    Road = (A*X2) + (B*Y2) + C.

violation(Sim, Time2, Id) :-
    side(Sim, Time1, Road1, Id, Id2),
    side(Sim, Time2, Road2, Id, Id2),
    Road1 < 0, Road2 >= 0,
    Time2 = Time1 + 1.

#show violation/3.
