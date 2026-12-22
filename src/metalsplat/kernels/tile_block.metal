// Pixel of a 16x16 tile for thread `idx`, numbered block by block: 32
// consecutive threads (a SIMD group) cover 8x4 pixels, not a 16x2 strip.
// Other tile sizes keep Metal's order; the culling is correct for any order.
inline uint2 tile_pixel(uint idx, uint2 local_pos, int tile_size) {
    if (tile_size != 16) return local_pos;
    return uint2((idx & 7u) + ((idx >> 5) & 1u) * 8u,
                 ((idx >> 3) & 3u) + ((idx >> 6) & 3u) * 4u);
}
