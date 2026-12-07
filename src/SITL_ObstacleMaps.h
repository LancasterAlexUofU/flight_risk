/*
 * Obstacle layouts for the custom ArduPilot SITL LD06 ray caster.
 * Coordinates are centimetres in local North/East, relative to post_origin.
 */
#pragma once

#include <stdlib.h>
#include <string.h>

namespace SITLObstacleMaps {

struct Wall {
    float start_north_cm;
    float start_east_cm;
    float end_north_cm;
    float end_east_cm;
};

struct Map {
    const char *name;
    const Wall *walls;
    unsigned int wall_count;
};

static const Wall box_walls[] = {
    {-600.0f, -600.0f, -600.0f,  600.0f},
    {-600.0f,  600.0f,  600.0f,  600.0f},
    { 600.0f,  600.0f,  600.0f, -600.0f},
    { 600.0f, -600.0f, -600.0f, -600.0f},
};

// Three irregular building footprints with street corridors and an open
// intersection. Asymmetric offsets make turns and scan geometry less uniform.
static const Wall city1_walls[] = {
    // Northwest block, 8 m x 6 m.
    {-1100.0f, -1100.0f,  -300.0f, -1100.0f},
    { -300.0f, -1100.0f,  -300.0f,  -500.0f},
    { -300.0f,  -500.0f, -1100.0f,  -500.0f},
    {-1100.0f,  -500.0f, -1100.0f, -1100.0f},

    // Northeast block, with a small chamfered corner.
    { -900.0f,   200.0f,  -900.0f,  1100.0f},
    { -900.0f,  1100.0f,  -350.0f,  1100.0f},
    { -350.0f,  1100.0f,  -250.0f,  1000.0f},
    { -250.0f,  1000.0f,  -250.0f,   200.0f},
    { -250.0f,   200.0f,  -900.0f,   200.0f},

    // Southwest block, intentionally narrower and offset from the grid.
    {  250.0f, -1000.0f,  1050.0f, -1000.0f},
    { 1050.0f, -1000.0f,  1050.0f,  -350.0f},
    { 1050.0f,  -350.0f,   250.0f,  -350.0f},
    {  250.0f,  -350.0f,   250.0f, -1000.0f},

    // A short standalone building on the southeast side.
    {  450.0f,   250.0f,   450.0f,   850.0f},
    {  450.0f,   850.0f,   900.0f,   850.0f},
    {  900.0f,   850.0f,   900.0f,   250.0f},
    {  900.0f,   250.0f,   450.0f,   250.0f},
};

inline const Map &selected_map()
{
    const char *requested = getenv("SITL_OBSTACLE_MAP");
    if (requested != NULL && strcmp(requested, "city-1") == 0) {
        static const Map city = {
            "city-1", city1_walls,
            sizeof(city1_walls) / sizeof(city1_walls[0])
        };
        return city;
    }

    static const Map box = {
        "box", box_walls, sizeof(box_walls) / sizeof(box_walls[0])
    };
    return box;
}

}  // namespace SITLObstacleMaps
