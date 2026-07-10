/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6971
 * Dataset record id: teacher::codenet_99c8be574081f378_simple_seed::grounded_direct_v1
 * sample_id: codenet_99c8be574081f378_simple_seed
 * split: val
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
int count_paths_simple(int a, int b, const int *blocked, int *roadnet) {
    int i;
    int j;
    int stride = b + 1;
    int total = (a + 1) * (b + 1);
    for (i = 0; i < total; ++i) {
        roadnet[i] = 0;
    }
    roadnet[stride + 1] = blocked[0] == 0 ? 1 : 0;
    for (i = 1; i <= a; ++i) {
        for (j = 1; j <= b; ++j) {
            int cell = i * stride + j;
            if ((i != 1 || j != 1) && blocked[(i - 1) * b + (j - 1)] == 0) {
                roadnet[cell] = roadnet[cell - stride] + roadnet[cell - 1];
            }
        }
    }
    return roadnet[a * stride + b];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_paths_simple(int a, int b, const int *blocked, int *roadnet)
{
    int stride = b + 1;
    int total = (a + 1) * (b + 1);

    for (int i = 0; i < total; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(roadnet + i, vzero, vl);
        i += (int)vl;
    }

    roadnet[stride + 1] = (blocked[0] == 0) ? 1 : 0;

    for (int i = 1; i <= a; ++i) {
        int row_base = i * stride;
        int above_base = row_base - stride;
        int blk_base = (i - 1) * b;

        for (int j = 1; j <= b; ++j) {
            if (i == 1 && j == 1) {
                continue;
            }
            if (blocked[blk_base + (j - 1)] == 0) {
                int cell = row_base + j;
                roadnet[cell] = roadnet[above_base + j] + roadnet[cell - 1];
            }
        }
    }

    return roadnet[a * stride + b];
}
