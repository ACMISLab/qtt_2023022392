/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5679
 * Dataset record id: teacher::codenet_e71f838fbdddc230_simple_seed::grounded_direct_v1
 * sample_id: codenet_e71f838fbdddc230_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
void eratos_simple_seed(int N, int *restrict Eratos) {
    if (N > 0) {
        Eratos[0] = 0;
    }
    if (N > 1) {
        Eratos[1] = 0;
    }

    for (int i = 2; i < N; ++i) {
        if (Eratos[i] != 0) {
            for (int j = 2; i * j < N; ++j) {
                Eratos[i * j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void eratos_simple_seed(int N, int *restrict Eratos)
{
    if (N > 0) {
        Eratos[0] = 0;
    }
    if (N > 1) {
        Eratos[1] = 0;
    }

    for (int i = 2; i < N; ++i) {
        if (Eratos[i] != 0) {
            long long start_ll = (long long)i * 2;
            if (start_ll >= (long long)N) {
                continue;
            }

            int start = (int)start_ll;
            int count = (int)(((long long)(N - 1) - (long long)start) / (long long)i + 1);
            ptrdiff_t bstride = (ptrdiff_t)i * (ptrdiff_t)sizeof(int32_t);
            if (count <= 0) {
                continue;
            }

            size_t vlmax = __riscv_vsetvlmax_e32m1();
            int vl_i = (int)vlmax;
            vint32m1_t vzmax = __riscv_vmv_v_x_i32m1(0, vlmax);

            int k = 0;
            int vec_end = (vl_i > 0) ? ((count / vl_i) * vl_i) : 0;
            while (k < vec_end) {
                int32_t *base =
                    (int32_t *)Eratos + (long long)start + (long long)k * (long long)i;
                __riscv_vsse32_v_i32m1(base, bstride, vzmax, vlmax);
                k += vl_i;
            }

            while (k < count) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(count - k));
                vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
                int32_t *base =
                    (int32_t *)Eratos + (long long)start + (long long)k * (long long)i;
                __riscv_vsse32_v_i32m1(base, bstride, vz, vl);
                k += (int)vl;
            }
        }
    }
}
