/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1848
 * Dataset record id: teacher::codenet_42337617805a822b_simple_seed::grounded_direct_v1
 * sample_id: codenet_42337617805a822b_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
 * profile_bucket: vec1d_int
 *
 * The scalar implementation is kept in a disabled block so this file
 * can still be opened or compiled with only the active RVV function visible.
 */

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <math.h>
#include <riscv_vector.h>

/* ===== Scalar function from the prompt ===== */
#if 0
int simple_maze_distance(const char *maze, int *d, int n, int start, int goal) {
    int p = start;
    d[p] = 0;
    while (p < goal && p + 1 < n) {
        if (maze[p + 1] == 'X') return -1;
        d[p + 1] = d[p] + 1;
        ++p;
    }
    if (p == goal) return d[goal];
    return -1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_maze_distance(const char *maze, int *d, int n, int start, int goal)
{
    int p = start;
    int dist = 0;
    d[p] = 0;

    int end = goal;
    int n1 = n - 1;
    if (end > n1) end = n1;

    while (p < goal && p + 1 < n) {
        int steps_rem = end - p;
        if (steps_rem <= 0) break;

        const unsigned char *mp = (const unsigned char *)maze + (size_t)p + 1;

        int run = steps_rem;
        size_t off = 0;
        while (off < (size_t)steps_rem) {
            size_t vl = __riscv_vsetvl_e8m1((size_t)steps_rem - off);
            vuint8m1_t v = __riscv_vle8_v_u8m1(mp + off, vl);
            vbool8_t m = __riscv_vmseq_vx_u8m1_b8(v, (unsigned char)'X', vl);
            long idx = __riscv_vfirst_m_b8(m, vl);
            if (idx >= 0) {
                run = (int)(off + (size_t)idx);
                break;
            }
            off += vl;
        }

        if (run == 0) return -1;

        int *dp = d + p + 1;
        int base = dist + 1;
        int remaining = run;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t v = __riscv_vadd_vx_u32m1(vid, (uint32_t)base, vl);
            __riscv_vse32_v_u32m1((uint32_t *)dp, v, vl);
            dp += vl;
            base += (int)vl;
            remaining -= (int)vl;
        }

        p += run;
        dist += run;

        if (p == goal) return d[goal];
        if (run < steps_rem) return -1;
    }

    if (p == goal) return d[goal];
    return -1;
}
