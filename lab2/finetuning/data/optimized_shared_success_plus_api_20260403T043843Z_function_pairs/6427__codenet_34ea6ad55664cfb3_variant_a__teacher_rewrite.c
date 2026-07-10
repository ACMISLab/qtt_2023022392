/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6427
 * Dataset record id: teacher::codenet_34ea6ad55664cfb3_variant_a::minimal_main_loop_v1
 * sample_id: codenet_34ea6ad55664cfb3_variant_a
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
long long grouped_stride_prune_sum(const int *data, unsigned long n, unsigned long stride, int tolerance, int *alive, int *partial) {
    if (stride == 0) {
        stride = 1;
    }

    for (unsigned long i = 0; i < n; ++i) {
        alive[i] = 1;
        partial[i] = 0;
    }

    for (unsigned long i = 0; i < n; ++i) {
        if (!alive[i]) {
            continue;
        }

        int base = data[i];
        for (unsigned long j = i + stride; j < n; j += stride) {
            int diff = data[j] - base;
            if (diff < 0) {
                diff = -diff;
            }

            if (diff <= tolerance) {
                partial[i] += data[j];
                alive[j] = 0;
            } else if (data[j] < base) {
                partial[j] += base - data[j];
            }
        }
    }

    long long total = 0;
    for (unsigned long i = 0; i < n; ++i) {
        if (alive[i]) {
            total += (long long)data[i] + (long long)partial[i];
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long grouped_stride_prune_sum(const int *data, unsigned long n, unsigned long stride, int tolerance, int *alive, int *partial)
{
    if (stride == 0) {
        stride = 1;
    }

    const size_t vlmax32 = __riscv_vsetvlmax_e32m1();
    const size_t vlmax64 = __riscv_vsetvlmax_e64m2();

    for (unsigned long i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int *)(alive + i), vone, vl);
        __riscv_vse32_v_i32m1((int *)(partial + i), vzero, vl);
        i += (unsigned long)vl;
    }

    if (stride < n) {
        ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

        for (unsigned long i = 0; i < n; ++i) {
            if (!alive[i]) {
                continue;
            }

            int base = data[i];

            if (tolerance < 0) {
                for (unsigned long j = i + stride; j < n; ) {
                    unsigned long rem = (n - j + stride - 1) / stride;
                    size_t vl = __riscv_vsetvl_e32m1((size_t)rem);

                    vint32m1_t vdata = __riscv_vlse32_v_i32m1((const int *)(data + j), byte_stride, vl);
                    vint32m1_t vpartial = __riscv_vlse32_v_i32m1((const int *)(partial + j), byte_stride, vl);

                    vbool32_t mask_below = __riscv_vmslt_vx_i32m1_b32(vdata, base, vl);
                    vint32m1_t vdelta = __riscv_vrsub_vx_i32m1(vdata, base, vl);
                    vint32m1_t vpartial_added = __riscv_vadd_vv_i32m1(vpartial, vdelta, vl);
                    vint32m1_t vpartial_out = __riscv_vmerge_vvm_i32m1(vpartial, vpartial_added, mask_below, vl);
                    __riscv_vsse32_v_i32m1((int *)(partial + j), byte_stride, vpartial_out, vl);

                    j += (unsigned long)vl * stride;
                }
            } else {
                long long lo64 = (long long)base - (long long)tolerance;
                long long hi64 = (long long)base + (long long)tolerance;
                int lo = (lo64 < (-2147483647LL - 1LL)) ? (-2147483647 - 1) : (lo64 > 2147483647LL ? 2147483647 : (int)lo64);
                int hi = (hi64 < (-2147483647LL - 1LL)) ? (-2147483647 - 1) : (hi64 > 2147483647LL ? 2147483647 : (int)hi64);

                vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax32);
                for (unsigned long j = i + stride; j < n; ) {
                    unsigned long rem = (n - j + stride - 1) / stride;
                    size_t vl = __riscv_vsetvl_e32m1((size_t)rem);

                    vint32m1_t vdata = __riscv_vlse32_v_i32m1((const int *)(data + j), byte_stride, vl);
                    vint32m1_t valive = __riscv_vlse32_v_i32m1((const int *)(alive + j), byte_stride, vl);
                    vint32m1_t vpartial = __riscv_vlse32_v_i32m1((const int *)(partial + j), byte_stride, vl);

                    vbool32_t mask_ge = __riscv_vmsge_vx_i32m1_b32(vdata, lo, vl);
                    vbool32_t mask_le = __riscv_vmsle_vx_i32m1_b32(vdata, hi, vl);
                    vbool32_t mask_in = __riscv_vmand_mm_b32(mask_ge, mask_le, vl);

                    vint32m1_t valive_out = __riscv_vmerge_vxm_i32m1(valive, 0, mask_in, vl);
                    __riscv_vsse32_v_i32m1((int *)(alive + j), byte_stride, valive_out, vl);

                    vbool32_t mask_out = __riscv_vmnot_m_b32(mask_in, vl);
                    vint32m1_t vcontrib = __riscv_vmerge_vxm_i32m1(vdata, 0, mask_out, vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, vcontrib, vl);

                    vbool32_t mask_below = __riscv_vmslt_vx_i32m1_b32(vdata, lo, vl);
                    vint32m1_t vdelta = __riscv_vrsub_vx_i32m1(vdata, base, vl);
                    vint32m1_t vpartial_added = __riscv_vadd_vv_i32m1(vpartial, vdelta, vl);
                    vint32m1_t vpartial_out = __riscv_vmerge_vvm_i32m1(vpartial, vpartial_added, mask_below, vl);
                    __riscv_vsse32_v_i32m1((int *)(partial + j), byte_stride, vpartial_out, vl);

                    j += (unsigned long)vl * stride;
                }

                vint32m1_t vacc0 = __riscv_vmv_v_x_i32m1(0, vlmax32);
                vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vacc0, vlmax32);
                int add_i = __riscv_vmv_x_s_i32m1_i32(vred);
                partial[i] += add_i;
            }
        }
    }

    vint64m2_t vacc_total = __riscv_vmv_v_x_i64m2(0, vlmax64);
    for (unsigned long i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t valive = __riscv_vle32_v_i32m1((const int32_t *)(alive + i), vl);
        vint32m1_t vdata = __riscv_vle32_v_i32m1((const int32_t *)(data + i), vl);
        vint32m1_t vpartial = __riscv_vle32_v_i32m1((const int32_t *)(partial + i), vl);

        vbool32_t mask_alive = __riscv_vmsne_vx_i32m1_b32(valive, 0, vl);
        vbool32_t mask_dead = __riscv_vmnot_m_b32(mask_alive, vl);

        vint64m2_t vsum = __riscv_vwadd_vv_i64m2(vdata, vpartial, vl);
        vint64m2_t vcontrib = __riscv_vmerge_vxm_i64m2(vsum, 0, mask_dead, vl);
        vacc_total = __riscv_vadd_vv_i64m2(vacc_total, vcontrib, vl);

        i += (unsigned long)vl;
    }

    vint64m1_t vacc0 = __riscv_vmv_v_x_i64m1(0, vlmax64);
    vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc_total, vacc0, vlmax64);
    long long total = __riscv_vmv_x_s_i64m1_i64(vred);

    return total;
}
