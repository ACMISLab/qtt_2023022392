/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2965
 * Dataset record id: teacher::codenet_6d6c29e49bc7917c_simple_seed::grounded_direct_v1
 * sample_id: codenet_6d6c29e49bc7917c_simple_seed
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
int copy_map_and_check_goal(int h, int w, const int map[h][w], int map_t[h][w])
{
    int goal = 0;

    for (int i = 0; i < h; i++)
    {
        for (int j = 0; j < w; j++)
        {
            int v = map[i][j];
            map_t[i][j] = v;
            if (v == 1)
            {
                goal = 1;
            }
        }
    }

    return goal;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int copy_map_and_check_goal(int h, int w, const int map[h][w], int map_t[h][w])
{
    int goal = 0;

    for (int i = 0; i < h; i++) {
        const int32_t *row = (const int32_t *)map[i];
        int32_t *row_t = (int32_t *)map_t[i];

        int j = 0;
        while (j < w) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(w - j));
            vint32m1_t v = __riscv_vle32_v_i32m1(row + j, vl);
            __riscv_vse32_v_i32m1(row_t + j, v, vl);

            if (!goal) {
                vbool32_t m = __riscv_vmseq_vx_i32m1_b32(v, 1, vl);
                goal = (__riscv_vcpop_m_b32(m, vl) != 0);
            }

            j += (int)vl;
        }
    }

    return goal;
}
