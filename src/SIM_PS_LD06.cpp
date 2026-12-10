/*
   This program is free software: you can redistribute it and/or modify
   it under the terms of the GNU General Public License as published by
   the Free Software Foundation, either version 3 of the License, or
   (at your option) any later version.

   This program is distributed in the hope that it will be useful,
   but WITHOUT ANY WARRANTY; without even the implied warranty of
   MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
   GNU General Public License for more details.

   You should have received a copy of the GNU General Public License
   along with this program.  If not, see <http://www.gnu.org/licenses/>.
 */
/*
  Simulator for the LD06 proximity sensors
*/

#include "SIM_config.h"

#if AP_SIM_PS_LD06_ENABLED

#include "SIM_PS_LD06.h"

#include <GCS_MAVLink/GCS.h>
#include <AP_BoardConfig/AP_BoardConfig.h>
#include <stdio.h>
#include <errno.h>
#include <AP_HAL/utility/sparse-endian.h>
#include <arpa/inet.h>
#include <sys/socket.h>
#include <unistd.h>
#include <stdlib.h>
#include <math.h>

using namespace SITL;

namespace {

constexpr uint16_t RAW_LD06_UDP_PORT = 14600;
constexpr double CITY_LAT_DEG = 51.8752066;
constexpr double CITY_LON_DEG = 14.6487830;

int raw_ld06_socket = -1;
sockaddr_in raw_ld06_destination {};
bool raw_ld06_bridge_initialized = false;

// SITL-only experiment. The unmodified scan is still sent to the Python
// monitor. A short-lived local command filters only the controller's copy.
// This is not suitable for real aircraft: an injected first return may hide
// a real object behind it.
int filter_socket = -1;
bool filter_initialized = false;
bool filter_active = false;
uint32_t filter_updated_ms = 0;
float filter_ax, filter_ay, filter_bx, filter_by;

void update_filter(uint32_t now_ms)
{
    if (getenv("SITL_LD06_FILTER") == nullptr) {
        return;
    }
    if (!filter_initialized) {
        filter_initialized = true;
        filter_socket = socket(AF_INET, SOCK_DGRAM, 0);
        sockaddr_in address {};
        address.sin_family = AF_INET;
        address.sin_port = htons(14601);
        address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        if (filter_socket < 0 || bind(filter_socket, (sockaddr *)&address, sizeof(address)) < 0) {
            fprintf(stderr, "LD06 filter control socket failed\n");
            if (filter_socket >= 0) { close(filter_socket); }
            filter_socket = -1;
            return;
        }
    }
    if (filter_socket < 0) { return; }
    char message[160];
    ssize_t count;
    while ((count = recv(filter_socket, message, sizeof(message)-1, MSG_DONTWAIT)) > 0) {
        message[count] = '\0';
        float ax, ay, bx, by;
        if (sscanf(message, "MASK %f %f %f %f", &ax, &ay, &bx, &by) == 4 &&
            isfinite(ax) && isfinite(ay) && isfinite(bx) && isfinite(by) &&
            hypotf(bx-ax, by-ay) >= 0.25f && hypotf(bx-ax, by-ay) <= 15.0f) {
            filter_ax=ax; filter_ay=ay; filter_bx=bx; filter_by=by;
            filter_updated_ms=now_ms;
            filter_active=true;
        } else {
            filter_active=false;
        }
    }
    if (now_ms - filter_updated_ms > 1000) { filter_active=false; }
}

bool filtered_point(float distance, float degrees)
{
    if (!filter_active || distance <= 0) { return false; }
    const float angle = degrees * float(M_PI / 180.0);
    const float x = distance * cosf(angle), y = distance * sinf(angle);
    const float dx = filter_bx-filter_ax, dy = filter_by-filter_ay;
    const float length2 = dx*dx + dy*dy;
    const float t = fmaxf(0, fminf(1, ((x-filter_ax)*dx + (y-filter_ay)*dy)/length2));
    return hypotf(x-(filter_ax+t*dx), y-(filter_ay+t*dy)) <= 0.18f;
}

void init_raw_ld06_bridge()
{
    if (raw_ld06_bridge_initialized) {
        return;
    }
    raw_ld06_bridge_initialized = true;

    raw_ld06_socket = socket(AF_INET, SOCK_DGRAM, 0);
    if (raw_ld06_socket < 0) {
        perror("Failed to create raw LD06 UDP socket");
        return;
    }

    raw_ld06_destination.sin_family = AF_INET;
    raw_ld06_destination.sin_port = htons(RAW_LD06_UDP_PORT);
    raw_ld06_destination.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    fprintf(stderr, "Raw LD06 bridge: UDP 127.0.0.1:14600\n");
}

void send_raw_ld06_packet(const uint8_t *packet, size_t packet_size)
{
    init_raw_ld06_bridge();

    if (raw_ld06_socket < 0) {
        return;
    }

    const ssize_t bytes_sent = sendto(
        raw_ld06_socket,
        packet,
        packet_size,
        0,
        reinterpret_cast<const sockaddr *>(&raw_ld06_destination),
        sizeof(raw_ld06_destination)
    );

    if (bytes_sent != static_cast<ssize_t>(packet_size)) {
        perror("Failed to forward raw LD06 packet");
    }
}

float spoof_distance_m(const Location &location, float bearing_deg)
{
    const char *attack = getenv("SITL_LD06_ATTACK");
    if (attack == nullptr || attack[0] == '\0') {
        return INFINITY;
    }
    const double east_m = (location.lng * 1.0e-7 - CITY_LON_DEG) *
                          111319.49 * cos(CITY_LAT_DEG * M_PI / 180.0);
    if (east_m < -3.0) {
        return INFINITY;
    }
    const float angle = bearing_deg * (float)(M_PI / 180.0);
    const float forward = cosf(angle);
    const float lateral = sinf(angle);
    if (strcmp(attack, "box") == 0) {
        return 2.5f / MAX(fabsf(forward), fabsf(lateral));
    }
    if (forward <= 0.0f) {
        return INFINITY;
    }
    const float distance = 3.0f / forward;
    return fabsf(distance * lateral) <= 5.0f ? distance : INFINITY;
}

}  // namespace

uint32_t PS_LD06::packet_for_location(const Location &location,
                                      uint8_t *data,
                                      uint8_t buflen)
{
    return 0;
}

void PS_LD06::update_input()
{
    // just discard any input
    char buffer[256];
    uint8_t buflen = 0;
    read_from_autopilot(&buffer[buflen], ARRAY_SIZE(buffer) - buflen - 1);
}

void PS_LD06::update_output(const Location &location)
{
    const uint32_t now_ms = AP_HAL::millis();
    if (last_scan_output_time_ms == 0) {
        last_scan_output_time_ms = now_ms;
        return;
    }
    const uint32_t time_delta_ms = (now_ms - last_scan_output_time_ms);

    // the driver and device only send/handle 12 readings at a time at
    // the moment
    const uint32_t sample_count = 12;
    float measurement_angles[12];

    const uint32_t samples_per_second = 4500;
    const float samples_per_ms = samples_per_second / 1000.0f;

    const uint32_t required_time_delta_ms = sample_count * samples_per_ms;

    if (time_delta_ms < required_time_delta_ms) {
        return;
    }
    // sanity check we're being called often enough:
    if (time_delta_ms / samples_per_ms > sample_count) {
        AP_HAL::panic("Not being called often enough");
    }

    const float degrees_per_s = 2152;  // see example datasheet page 8
    const float degrees_per_ms = degrees_per_s / 1000.0f;
    const float degrees_per_sample = degrees_per_ms / samples_per_ms;

    // ::fprintf(stderr, "Packing %u samples in for %ums interval (%f degrees/sample)\n", sample_count, time_delta_ms, degrees_per_sample);

    last_scan_output_time_ms += sample_count/samples_per_ms;

    const uint32_t required_send_buffer_size = 11 + 3*sample_count;
    if (required_send_buffer_size > send_buffer_size) {
        if (send_buffer != nullptr) {
            free(send_buffer);
        }
        send_buffer = (uint8_t*)malloc(required_send_buffer_size);
        if (send_buffer == nullptr) {
            AP_BoardConfig::allocation_error("LD06 send buffer");
        }
        send_buffer_size = required_send_buffer_size;
    }

    struct PACKED PacketStart {
        uint8_t preamble;
        uint8_t length : 5;
        uint8_t reserved : 3;
        uint16_t angular_rate;  // degrees/second
        uint16_t start_angle;  // centidegrees
    };
    struct PACKED Measurement {
        uint16_t distance;
        uint8_t confidence;
    };
    struct PACKED PacketEnd {
        uint16_t end_angle;
        uint16_t timestamp;
        uint8_t crc;
    };

    PacketStart &packet_start = *((PacketStart*)send_buffer);

    packet_start.preamble = 0x54;
    packet_start.length = sample_count;
    packet_start.angular_rate = htole16(degrees_per_s);
    packet_start.start_angle = htole16(last_degrees_bf * 100);

    uint16_t offset = sizeof(PacketStart);

    for (uint32_t i=0; i<sample_count; i++) {
        const float current_degrees_bf = fmod((last_degrees_bf + degrees_per_sample), 360.0f);
        last_degrees_bf = current_degrees_bf;
        measurement_angles[i] = current_degrees_bf;

        float distance = measure_distance_at_angle_bf(location, current_degrees_bf);
        const float spoof_distance = spoof_distance_m(location, current_degrees_bf);
        if (isfinite(spoof_distance)) {
            const char *attack_mode = getenv("SITL_LD06_ATTACK_MODE");
            if (attack_mode != nullptr && strcmp(attack_mode, "override") == 0) {
                distance = spoof_distance;
            } else {
                distance = MIN(distance, spoof_distance);
            }
        } else if (getenv("SITL_LD06_ATTACK_MODE") != nullptr &&
                   strcmp(getenv("SITL_LD06_ATTACK_MODE"), "override") == 0 &&
                   getenv("SITL_LD06_ATTACK") != nullptr &&
                   location.lng * 1.0e-7 >= CITY_LON_DEG -
                       3.0 / (111319.49 * cos(CITY_LAT_DEG * M_PI / 180.0))) {
            distance = 0.0f;
        }
        // ::fprintf(stderr, "SIM: %f=%fm\n", current_degrees_bf, distance);

        uint8_t confidence = 29; // random number; driver checks this
        if (distance > 12.0) {  // 12 metre max range
            // return 0 for out-of-range; is this correct?
            distance = 0.0f;
            confidence = 0;
        }

        Measurement &measurement = *((Measurement*)&send_buffer[offset]);

        measurement.distance = htole16(distance * 1000);  // m -> mm
        measurement.confidence = confidence;

        offset += sizeof(Measurement);
    }

    PacketEnd &packet_end = *((PacketEnd*)&send_buffer[offset]);

    packet_end.end_angle = htole16(last_degrees_bf * 100);  // centidegrees
    packet_end.timestamp = htole16(0);  // milliseconds
    offset += sizeof(PacketEnd);

    packet_end.crc = crc8_generic(&send_buffer[0], offset-1, 0x4D);

    send_raw_ld06_packet(send_buffer, offset);

    update_filter(now_ms);
    for (uint32_t i = 0; i < sample_count; i++) {
        Measurement &measurement = *((Measurement*)&send_buffer[sizeof(PacketStart) + i*sizeof(Measurement)]);
        const float distance = le16toh(measurement.distance) * 0.001f;
        if (filtered_point(distance, measurement_angles[i])) {
            measurement.distance = htole16(0);
            measurement.confidence = 0;
        }
    }
    packet_end.crc = crc8_generic(&send_buffer[0], offset-1, 0x4D);

    const ssize_t ret = write_to_autopilot((const char*)send_buffer, offset);
    if (ret != offset) {
        // abort();  // there are startup issues with this, we fill things up before the driver is ready
    }
}

void PS_LD06::update(const Location &location)
{
    update_input();
    update_output(location);
}

#endif  // AP_SIM_PS_LD06_ENABLED
