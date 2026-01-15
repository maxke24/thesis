buslane(S, L, R) :- lane(S, L, R, "bus").

side(S, T, P, I, I2) :-
    pos(S, T, I, X, Y, A, B, C, L, R),
    pos(S, T, I2, X2, Y2, A2, B2, C2, L2, R),
    I != I2,
    L = L2 + 1,
    not buslane(S, L, R),
    not buslane(S, L2, R),
    P= (A*X2) + (B*Y2) + C.

violation(S, T2, I) :-
    side(S, T1, P1, I, I2),
    side(S, T2, P2, I, I2),
    P1 < 0, P2 >= 0,
    T2 = T1 + 1.

#show violation/3.
