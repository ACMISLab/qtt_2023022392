/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6063
 * Dataset record id: teacher::codenet_4e6afda434c2905d_variant_a::whitelist_strict_v1
 * sample_id: codenet_4e6afda434c2905d_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
long long fold_strided_minima(int *x, int n, int *valid, int floor_value) {
    if (x == 0 || valid == 0 || n <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        valid[i] = (x[i] >= floor_value) ? 1 : 0;
    }

    for (int stride = 2; stride < n; ++stride) {
        int anchor_index = stride - 1;
        if (!valid[anchor_index]) {
            continue;
        }

        int anchor = x[anchor_index];
        for (int j = anchor_index + stride; j < n; j += stride) {
            int current = *(x + j);
            if (current > anchor) {
                x[j] = anchor + (current - anchor) / 2;
            } else if (current < floor_value || anchor - current > stride) {
                valid[j] = 0;
            }
        }
    }

    long long sum = 0;
    for (int i = 0; i < n; ++i) {
        if (valid[i]) {
            sum += x[i];
        }
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long fold_strided_minima(int *x, int n, int *valid, int floor_value)
{
    if (x == 0 || valid == 0 || n <= 0) {
        return 0;
    }

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vx = __riscv_vle32_v_i32m1(x + i, vl);
        vbool32_t m = __riscv_vmsge_vx_i32m1_b32(vx, floor_value, vl);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
        vint32m1_t vvalid = __riscv_vmerge_vvm_i32m1(vzero, vone, m, vl);
        __riscv_vse32_v_i32m1(valid + i, vvalid, vl);
        i += (int)vl;
    }

    for (int stride = 2; stride < n; ++stride) {
        int anchor_index = stride - 1;
        if (!valid[anchor_index]) {
            continue;
        }

        int anchor = x[anchor_index];
        for (int j = anchor_index + stride; j < n; j += stride) {
            int current = x[j];
            if (current > anchor) {
                x[j] = anchor + (current - anchor) / 2;
            } else if (current < floor_value || anchor - current > stride) {
                valid[j] = 0;
            }
        }
    }

    size_t vl_acc = __riscv_vsetvl_e64m2((size_t)n);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vl_acc);

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vx = __riscv_vle32_v_i32m1(x + i, vl);
        vint32m1_t vv = __riscv_vle32_v_i32m1(valid + i, vl);
        vbool32_t m = __riscv_vmsne_vx_i32m1_b32(vv, 0, vl);
        vint64m2_t vx64 = __riscv_vsext_vf2_i64m2(vx, vl);
        vint64m2_t vzero64 = __riscv_vmv_v_x_i64m2(0, vl);
        vint64m2_t vadd64 = __riscv_vmerge_vvm_i64m2(vzero64, vx64, m, vl);
        vacc = __riscv_vadd_vv_i64m2(vacc, vadd64, vl);
        i += (int)vl;
    }

    (void)__riscv_vsetvl_e64m2(vl_acc);
    vint64m1_t v0 = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(vacc, v0, vl_acc);
    long long sum = (long long)__riscv_vmv_x_s_i64m1_i64(vsum);
    return sum;
}
