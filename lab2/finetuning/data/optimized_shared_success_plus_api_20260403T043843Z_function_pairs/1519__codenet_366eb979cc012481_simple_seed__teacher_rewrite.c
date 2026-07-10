/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1519
 * Dataset record id: teacher::codenet_366eb979cc012481_simple_seed::grounded_direct_v1
 * sample_id: codenet_366eb979cc012481_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
 * profile_bucket: mat2d_int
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
int simple_grid_distance(const char *field, unsigned char *visited, int h, int w, int start, int goal) {
    int n = h * w;
    int cur = start;
    int dist = 0;
    while (dist <= n) {
        if (cur < 0 || cur >= n) return -1;
        if (field[cur] == 'X' || visited[cur]) return -1;
        visited[cur] = 1;
        if (cur == goal) return dist;
        cur = cur + 1;
        dist = dist + 1;
    }
    return -1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_grid_distance(const char *field, unsigned char *visited, int h, int w, int start, int goal)
{
    int n = h * w;
    int cur = start;
    int dist = 0;

    while (dist <= n) {
        if (cur < 0 || cur >= n) {
            return -1;
        }

        size_t vl = __riscv_vsetvl_e8m1((size_t)(n - cur));
        vuint8m1_t vfield = __riscv_vle8_v_u8m1((const uint8_t *)(field + cur), vl);
        vuint8m1_t vvis = __riscv_vle8_v_u8m1((const uint8_t *)(visited + cur), vl);

        vbool8_t mask_x = __riscv_vmseq_vx_u8m1_b8(vfield, (uint8_t)'X', vl);
        vbool8_t mask_vis = __riscv_vmsne_vx_u8m1_b8(vvis, (uint8_t)0, vl);
        vbool8_t mask_bad = __riscv_vmor_mm_b8(mask_x, mask_vis, vl);
        long bad_pos = __riscv_vfirst_m_b8(mask_bad, vl);

        int goal_off = goal - cur;
        if ((unsigned)goal_off < (unsigned)vl) {
            if (bad_pos >= 0 && bad_pos <= goal_off) {
                for (int i = 0; i < (int)bad_pos; ++i) {
                    visited[cur + i] = 1;
                }
                return -1;
            }
            for (int i = 0; i <= goal_off; ++i) {
                visited[cur + i] = 1;
            }
            return dist + goal_off;
        }

        if (bad_pos >= 0) {
            for (int i = 0; i < (int)bad_pos; ++i) {
                visited[cur + i] = 1;
            }
            return -1;
        }

        vuint8m1_t vone = __riscv_vmv_v_x_u8m1((uint8_t)1, vl);
        __riscv_vse8_v_u8m1((uint8_t *)(visited + cur), vone, vl);
        cur += (int)vl;
        dist += (int)vl;
    }

    return -1;
}
