/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0387
 * Dataset record id: teacher::codenet_06ee8181238c4183_variant_a::grounded_direct_v1
 * sample_id: codenet_06ee8181238c4183_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
long long strided_partition_min_sum(const int *data, int length, int left, int right, int stride)
{
    if (length <= 0) return 0;
    if (stride <= 0) stride = 1;

    if (left > right) {
        int t = left;
        left = right;
        right = t;
    }
    if (left < 0) left = 0;
    if (right > length) right = length;

    long long sum_in = 0;
    long long sum_out = 0;
    int debt = 0;

    for (int i = 0; i < length; i += stride) {
        int v = *(data + i);
        if (i >= left && i < right) {
            if (v >= 0) {
                sum_in += v;
            } else {
                sum_in += -v;
                debt++;
            }
        } else {
            if (debt > 0 && v > 0) {
                sum_out += v / 2;
                debt--;
            } else {
                sum_out += (v >= 0) ? v : -v;
            }
        }
    }

    return (sum_in < sum_out) ? sum_in : sum_out;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long strided_partition_min_sum(const int *data, int length, int left, int right, int stride)
{
    if (length <= 0)
        return 0;
    if (stride <= 0)
        stride = 1;

    if (left > right) {
        int t = left;
        left = right;
        right = t;
    }
    if (left < 0)
        left = 0;
    if (right > length)
        right = length;

    long long sum_in = 0;
    long long sum_out = 0;
    int debt = 0;

    int steps = (int)(((long long)length + (long long)stride - 1LL) / (long long)stride);
    int left_step = (int)(((long long)left + (long long)stride - 1LL) / (long long)stride);
    int right_step = (int)(((long long)right + (long long)stride - 1LL) / (long long)stride);

    if (left_step < 0)
        left_step = 0;
    if (right_step < 0)
        right_step = 0;
    if (left_step > steps)
        left_step = steps;
    if (right_step > steps)
        right_step = steps;

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    int idx = 0;

    while (idx < left_step) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(left_step - idx));

        __riscv_vsetvl_e32m1(vl);
        vint32m1_t v =
            __riscv_vlse32_v_i32m1(data + (ptrdiff_t)idx * stride, byte_stride, vl);

        vint32m1_t sign = __riscv_vsra_vx_i32m1(v, 31, vl);
        vint32m1_t x = __riscv_vxor_vv_i32m1(v, sign, vl);
        vint32m1_t vabs = __riscv_vsub_vv_i32m1(x, sign, vl);

        __riscv_vsetvl_e64m1(vl);
        vint64m1_t z = __riscv_vmv_v_x_i64m1(0, vl);
        vint64m1_t red = __riscv_vwredsum_vs_i32m1_i64m1(vabs, z, vl);
        sum_out += (long long)__riscv_vmv_x_s_i64m1_i64(red);

        idx += (int)vl;
    }

    while (idx < right_step) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(right_step - idx));

        __riscv_vsetvl_e32m1(vl);
        vint32m1_t v =
            __riscv_vlse32_v_i32m1(data + (ptrdiff_t)idx * stride, byte_stride, vl);

        vbool32_t neg = __riscv_vmslt_vx_i32m1_b32(v, 0, vl);
        debt += (int)__riscv_vcpop_m_b32(neg, vl);

        vint32m1_t sign = __riscv_vsra_vx_i32m1(v, 31, vl);
        vint32m1_t x = __riscv_vxor_vv_i32m1(v, sign, vl);
        vint32m1_t vabs = __riscv_vsub_vv_i32m1(x, sign, vl);

        __riscv_vsetvl_e64m1(vl);
        vint64m1_t z = __riscv_vmv_v_x_i64m1(0, vl);
        vint64m1_t red = __riscv_vwredsum_vs_i32m1_i64m1(vabs, z, vl);
        sum_in += (long long)__riscv_vmv_x_s_i64m1_i64(red);

        idx += (int)vl;
    }

    while (idx < steps) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(steps - idx));

        __riscv_vsetvl_e32m1(vl);
        vint32m1_t v =
            __riscv_vlse32_v_i32m1(data + (ptrdiff_t)idx * stride, byte_stride, vl);

        vint32m1_t sign = __riscv_vsra_vx_i32m1(v, 31, vl);
        vint32m1_t x = __riscv_vxor_vv_i32m1(v, sign, vl);
        vint32m1_t vabs = __riscv_vsub_vv_i32m1(x, sign, vl);

        if (debt > 0) {
            vbool32_t pos = __riscv_vmsgt_vx_i32m1_b32(v, 0, vl);
            size_t pos_count = __riscv_vcpop_m_b32(pos, vl);

            int take = debt;
            if ((size_t)take > pos_count)
                take = (int)pos_count;

            if (take > 0) {
                vbool32_t disc;
                if ((size_t)take == pos_count) {
                    disc = pos;
                } else {
                    vuint32m1_t iota = __riscv_viota_m_u32m1(pos, vl);
                    vbool32_t firstk =
                        __riscv_vmsltu_vx_u32m1_b32(iota, (unsigned)take, vl);
                    disc = __riscv_vmand_mm_b32(pos, firstk, vl);
                }

                vint32m1_t half = __riscv_vsra_vx_i32m1(v, 1, vl);
                vint32m1_t diff = __riscv_vsub_vv_i32m1(vabs, half, vl);
                vabs = __riscv_vsub_vv_i32m1_m(disc, vabs, diff, vl);

                debt -= take;
            }
        }

        __riscv_vsetvl_e64m1(vl);
        vint64m1_t z = __riscv_vmv_v_x_i64m1(0, vl);
        vint64m1_t red = __riscv_vwredsum_vs_i32m1_i64m1(vabs, z, vl);
        sum_out += (long long)__riscv_vmv_x_s_i64m1_i64(red);

        idx += (int)vl;
    }

    return (sum_in < sum_out) ? sum_in : sum_out;
}
