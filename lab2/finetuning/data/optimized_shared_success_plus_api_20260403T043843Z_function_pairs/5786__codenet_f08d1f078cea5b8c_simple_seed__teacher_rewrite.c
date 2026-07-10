/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5786
 * Dataset record id: teacher::codenet_f08d1f078cea5b8c_simple_seed::grounded_direct_v1
 * sample_id: codenet_f08d1f078cea5b8c_simple_seed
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
int simple_seed(int *restrict m, const int *restrict x, int L) {
    for (int i = 1; i < L; ++i) {
        int key = m[i];
        int j = i - 1;
        while (j >= 0 && m[j] > key) {
            m[j + 1] = m[j];
            --j;
        }
        m[j + 1] = key;
    }

    int a = 0;
    int b = 0;
    for (int i = 0; i < L; ++i) {
        a += m[i] * x[i];
        b += m[L - 1 - i] * x[i];
    }

    return a - b;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(int *restrict m, const int *restrict x, int L)
{
    for (int i = 1; i < L; ++i) {
        int key = m[i];
        int j = i - 1;
        while (j >= 0 && m[j] > key) {
            --j;
        }
        int insert_pos = j + 1;

        int remaining = i - insert_pos;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            int offset = insert_pos + (remaining - (int)vl);
            const int32_t *src = (const int32_t *)(m + offset);
            int32_t *dst = (int32_t *)(m + offset + 1);
            vint32m1_t v = __riscv_vle32_v_i32m1(src, vl);
            __riscv_vse32_v_i32m1(dst, v, vl);
            remaining -= (int)vl;
        }

        m[insert_pos] = key;
    }

    if (L <= 0) return 0;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)L);
    vint64m2_t vacc_a = __riscv_vmv_v_x_i64m2(0, vlmax);
    vint64m2_t vacc_b = __riscv_vmv_v_x_i64m2(0, vlmax);

    ptrdiff_t stride_m = -(ptrdiff_t)sizeof(int);
    int i = 0;
    while (i < L) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(L - i));

        vint32m1_t vm_fwd = __riscv_vle32_v_i32m1((const int32_t *)(m + i), vl);
        vint32m1_t vx = __riscv_vle32_v_i32m1((const int32_t *)(x + i), vl);
        vint32m1_t vm_rev = __riscv_vlse32_v_i32m1((const int32_t *)(m + (L - 1 - i)), stride_m, vl);

        vacc_a = __riscv_vadd_vv_i64m2(vacc_a, __riscv_vwmul_vv_i64m2(vm_fwd, vx, vl), vl);
        vacc_b = __riscv_vadd_vv_i64m2(vacc_b, __riscv_vwmul_vv_i64m2(vm_rev, vx, vl), vl);

        i += (int)vl;
    }

    vint64m1_t v0 = __riscv_vmv_v_x_i64m1(0, 1);
    long long a64 = __riscv_vmv_x_s_i64m1_i64(__riscv_vredsum_vs_i64m2_i64m1(vacc_a, v0, vlmax));
    long long b64 = __riscv_vmv_x_s_i64m1_i64(__riscv_vredsum_vs_i64m2_i64m1(vacc_b, v0, vlmax));
    return (int)(a64 - b64);
}
