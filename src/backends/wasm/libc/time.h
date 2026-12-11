#pragma once
typedef long time_t;
typedef long clock_t;
clock_t clock(void);
time_t time(time_t*);
#define CLOCKS_PER_SEC 1000000
