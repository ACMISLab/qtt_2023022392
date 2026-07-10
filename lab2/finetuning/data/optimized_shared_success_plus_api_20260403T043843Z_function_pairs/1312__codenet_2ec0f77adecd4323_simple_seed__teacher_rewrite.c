/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1312
 * Dataset record id: teacher::codenet_2ec0f77adecd4323_simple_seed::grounded_direct_v1
 * sample_id: codenet_2ec0f77adecd4323_simple_seed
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
int mark_column_runs_len3(int H, int W, int j, int *restrict g) {
    int marked = 0;
    int i = 0;

    while (i < H) {
        int v = g[i * W + j];
        int k = i + 1;

        while (k < H && v != 0 && v != -1 && g[k * W + j] == v) {
            ++k;
        }

        int d = (v != 0 && v != -1) ? (k - i) : 1;
        if (d >= 3) {
            for (int t = i; t < k; ++t) {
                g[t * W + j] = -1;
            }
            marked += d;
        }

        i += d;
    }

    return marked;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int mark_column_runs_len3(int H, int W, int j, int *restrict g)
{
    int marked = 0;

    if (W == 1 && j == 0) {
        int i = 0;
        while (i < H) {
            int v = g[i];
            int k = i + 1;

            while (k < H && v != 0 && v != -1 && g[k] == v) {
                ++k;
            }

            int d = (v != 0 && v != -1) ? (k - i) : 1;
            if (d >= 3) {
                int t = i;
                int rem = d;
                while (rem > 0) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)rem);
                    vint32m1_t neg1 = __riscv_vmv_v_x_i32m1(-1, vl);
                    __riscv_vse32_v_i32m1((int32_t *)(g + t), neg1, vl);
                    t += (int)vl;
                    rem -= (int)vl;
                }
                marked += d;
            }

            i += d;
        }
        return marked;
    }

    int i = 0;
    while (i < H) {
        int v = g[i * W + j];
        int k = i + 1;

        while (k < H && v != 0 && v != -1 && g[k * W + j] == v) {
            ++k;
        }

        int d = (v != 0 && v != -1) ? (k - i) : 1;
        if (d >= 3) {
            ptrdiff_t stride_bytes = (ptrdiff_t)W * (ptrdiff_t)sizeof(int32_t);
            int t = i;
            int rem = d;
            int32_t *base = (int32_t *)(g + (size_t)t * (size_t)W + (size_t)j);
            while (rem > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)rem);
                vint32m1_t neg1 = __riscv_vmv_v_x_i32m1(-1, vl);
                __riscv_vsse32_v_i32m1(base, stride_bytes, neg1, vl);
                base += vl * (size_t)W;
                rem -= (int)vl;
            }
            marked += d;
        }

        i += d;
    }

    return marked;
}
