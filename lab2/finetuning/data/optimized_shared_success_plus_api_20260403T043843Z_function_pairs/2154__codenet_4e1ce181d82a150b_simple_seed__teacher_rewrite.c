/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2154
 * Dataset record id: teacher::codenet_4e1ce181d82a150b_simple_seed::grounded_direct_v1
 * sample_id: codenet_4e1ce181d82a150b_simple_seed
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
void move_segment_to_front(int *v, int p, int c) {
    for (int i = 0; i < c; ++i) {
        int tmp = v[p - 1 + i];
        for (int j = p - 1 + i; j > i; --j) {
            v[j] = v[j - 1];
        }
        v[i] = tmp;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void move_segment_to_front(int *v, int p, int c)
{
    if (c <= 0) return;
    int a = p - 1;
    if (a <= 0) return;

    int32_t *v32 = (int32_t *)v;
    size_t A = (size_t)a;
    size_t B = (size_t)c;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);

    if (B <= A) {
        int32_t tmp[(size_t)c];

        size_t k = 0;
        for (; k + vlmax <= B; k += vlmax) {
            vint32m1_t vt = __riscv_vle32_v_i32m1(v32 + A + k, vlmax);
            __riscv_vse32_v_i32m1(tmp + k, vt, vlmax);
        }
        if (k < B) {
            size_t vl = B - k;
            vint32m1_t vt = __riscv_vle32_v_i32m1(v32 + A + k, vl);
            __riscv_vse32_v_i32m1(tmp + k, vt, vl);
        }

        size_t i = A;
        while (i > 0) {
            size_t vl = (i < vlmax) ? i : vlmax;
            i -= vl;
            vint32m1_t vs = __riscv_vle32_v_i32m1(v32 + i, vl);
            __riscv_vse32_v_i32m1(v32 + i + B, vs, vl);
        }

        k = 0;
        for (; k + vlmax <= B; k += vlmax) {
            vint32m1_t vt = __riscv_vle32_v_i32m1(tmp + k, vlmax);
            __riscv_vse32_v_i32m1(v32 + k, vt, vlmax);
        }
        if (k < B) {
            size_t vl = B - k;
            vint32m1_t vt = __riscv_vle32_v_i32m1(tmp + k, vl);
            __riscv_vse32_v_i32m1(v32 + k, vt, vl);
        }
    } else {
        int32_t tmp[(size_t)a];

        size_t k = 0;
        for (; k + vlmax <= A; k += vlmax) {
            vint32m1_t vt = __riscv_vle32_v_i32m1(v32 + k, vlmax);
            __riscv_vse32_v_i32m1(tmp + k, vt, vlmax);
        }
        if (k < A) {
            size_t vl = A - k;
            vint32m1_t vt = __riscv_vle32_v_i32m1(v32 + k, vl);
            __riscv_vse32_v_i32m1(tmp + k, vt, vl);
        }

        k = 0;
        for (; k + vlmax <= B; k += vlmax) {
            vint32m1_t vs = __riscv_vle32_v_i32m1(v32 + A + k, vlmax);
            __riscv_vse32_v_i32m1(v32 + k, vs, vlmax);
        }
        if (k < B) {
            size_t vl = B - k;
            vint32m1_t vs = __riscv_vle32_v_i32m1(v32 + A + k, vl);
            __riscv_vse32_v_i32m1(v32 + k, vs, vl);
        }

        k = 0;
        for (; k + vlmax <= A; k += vlmax) {
            vint32m1_t vt = __riscv_vle32_v_i32m1(tmp + k, vlmax);
            __riscv_vse32_v_i32m1(v32 + B + k, vt, vlmax);
        }
        if (k < A) {
            size_t vl = A - k;
            vint32m1_t vt = __riscv_vle32_v_i32m1(tmp + k, vl);
            __riscv_vse32_v_i32m1(v32 + B + k, vt, vl);
        }
    }
}
