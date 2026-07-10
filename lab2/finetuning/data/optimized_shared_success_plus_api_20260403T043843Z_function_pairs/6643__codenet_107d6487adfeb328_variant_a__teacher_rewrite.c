/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6643
 * Dataset record id: teacher::codenet_107d6487adfeb328_variant_a::grounded_direct_v1
 * sample_id: codenet_107d6487adfeb328_variant_a
 * split: val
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
int assess_unused_stride_sequence(const int *a, const unsigned char *used, int n, int stride, long long *sum_unused, int *max_unused) {
    if (a == 0 || used == 0 || sum_unused == 0 || max_unused == 0 || n <= 0 || stride <= 0) {
        return -1;
    }

    long long sum = 0;
    int has_value = 0;
    int prev = 0;
    int local_max = 0;
    int monotonic = 1;

    for (int i = 0; i < n; i += stride) {
        if (*(used + i) == 0) {
            int v = *(a + i);
            sum += (long long)v;

            if (!has_value) {
                prev = v;
                local_max = v;
                has_value = 1;
            } else {
                if (v < prev) {
                    monotonic = 0;
                }
                prev = v;
                if (v > local_max) {
                    local_max = v;
                }
            }
        }
    }

    if (!has_value) {
        *sum_unused = 0;
        *max_unused = 0;
        return 1;
    }

    *sum_unused = sum;
    *max_unused = local_max;
    return monotonic;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int assess_unused_stride_sequence(const int *a, const unsigned char *used, int n, int stride, long long *sum_unused, int *max_unused)
{
    if (a == 0 || used == 0 || sum_unused == 0 || max_unused == 0 || n <= 0 || stride <= 0) {
        return -1;
    }

    int has_value = 0;
    int prev = 0;
    int local_max = 0;
    int monotonic = 1;

    for (int i = 0; i < n; i += stride) {
        if (*(used + i) == 0) {
            int v = *(a + i);
            if (!has_value) {
                prev = v;
                local_max = v;
                has_value = 1;
            } else {
                if (v < prev) {
                    monotonic = 0;
                }
                prev = v;
                if (v > local_max) {
                    local_max = v;
                }
            }
        }
    }

    if (!has_value) {
        *sum_unused = 0;
        *max_unused = 0;
        return 1;
    }

    long long sum = 0;
    {
        ptrdiff_t stride_a = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);
        ptrdiff_t stride_used = (ptrdiff_t)stride * (ptrdiff_t)sizeof(uint8_t);
        size_t count = (size_t)(1 + (n - 1) / stride);

        size_t vlacc = __riscv_vsetvlmax_e32m1();
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlacc);

        size_t k = 0;
        while (k < count) {
            size_t vl = __riscv_vsetvl_e32m1(count - k);
            const int *pa = a + (k * (size_t)stride);
            const unsigned char *pu = used + (k * (size_t)stride);

            vint32m1_t va = __riscv_vlse32_v_i32m1((const int32_t *)pa, stride_a, vl);
            vuint8mf4_t vu = __riscv_vlse8_v_u8mf4((const uint8_t *)pu, stride_used, vl);
            vbool32_t m = __riscv_vmseq_vx_u8mf4_b32(vu, 0, vl);

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vsel = __riscv_vmerge_vvm_i32m1(va, vzero, m, vl);
            vacc = __riscv_vadd_vv_i32m1_tu(vacc, vacc, vsel, vl);

            k += vl;
        }

        vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, 1);
        vint64m1_t vred = __riscv_vwredsum_vs_i32m1_i64m1(vacc, vzero64, vlacc);
        sum = (long long)__riscv_vmv_x_s_i64m1_i64(vred);
    }

    *sum_unused = sum;
    *max_unused = local_max;
    return monotonic;
}
