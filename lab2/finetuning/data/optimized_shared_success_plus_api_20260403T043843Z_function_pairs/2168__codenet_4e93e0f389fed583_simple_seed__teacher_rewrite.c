/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2168
 * Dataset record id: teacher::codenet_4e93e0f389fed583_simple_seed::grounded_direct_v1
 * sample_id: codenet_4e93e0f389fed583_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
int count_islands(int h, int w, int *restrict map,
                  void (*walk_island)(int *map, int i, int j, int w, int h))
{
    int island_count = 0;
    for (int i = 0; i < h; ++i) {
        int *restrict row = map + i * w;
        for (int j = 0; j < w; ++j) {
            if (row[j] == 1) {
                ++island_count;
                row[j] = 2;
                walk_island(map, i, j, w, h);
            }
        }
    }
    return island_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_islands(int h, int w, int *restrict map, void (*walk_island)(int *map, int i, int j, int w, int h))
{
    int island_count = 0;

    for (int i = 0; i < h; ++i) {
        int *restrict row = map + i * w;

        int j = 0;
        while (j < w) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(w - j));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(row + j), vl);
            vbool32_t has_one = __riscv_vmseq_vx_i32m1_b32(v, 1, vl);
            if (__riscv_vcpop_m_b32(has_one, vl) == 0) {
                j += (int)vl;
                continue;
            }

            int j_end = j + (int)vl;
            for (; j < j_end; ++j) {
                if (row[j] == 1) {
                    ++island_count;
                    row[j] = 2;
                    walk_island(map, i, j, w, h);
                }
            }
        }
    }

    return island_count;
}
