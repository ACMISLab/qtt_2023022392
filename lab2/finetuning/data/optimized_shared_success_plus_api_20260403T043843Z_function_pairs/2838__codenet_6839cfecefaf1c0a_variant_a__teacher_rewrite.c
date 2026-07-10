/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2838
 * Dataset record id: teacher::codenet_6839cfecefaf1c0a_variant_a::grounded_direct_v1
 * sample_id: codenet_6839cfecefaf1c0a_variant_a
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
int count_strided_quadruple_matches(const int *data, int length, int target, int stride, int *accum, int accum_len) {
    if (data == 0 || accum == 0 || length <= 0 || stride <= 0 || accum_len <= 0) {
        return 0;
    }

    for (int i = 0; i < accum_len; ++i) {
        accum[i] = 0;
    }

    int matches = 0;
    for (int i = 0; i < length; i += stride) {
        int vi = *(data + i);
        for (int j = i + stride; j < length; j += stride) {
            int sum2 = vi + *(data + j);
            for (int k = j + stride; k < length; k += stride) {
                int sum3 = sum2 + *(data + k);
                for (int l = k + stride; l < length; l += stride) {
                    int total = sum3 + *(data + l);
                    int slot = (i + j + k + l) % accum_len;
                    if (total == target) {
                        ++matches;
                        accum[slot] += 1;
                    } else if (total < target) {
                        accum[slot] += (target - total);
                    }
                }
            }
        }
    }

    return matches;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_strided_quadruple_matches(const int *data, int length, int target, int stride, int *accum, int accum_len)
{
    if (data == 0 || accum == 0 || length <= 0 || stride <= 0 || accum_len <= 0) {
        return 0;
    }

    for (int i = 0; i < accum_len; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(accum_len - i));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(accum + i, vzero, vl);
        i += (int)vl;
    }

    int g = accum_len;
    int a = stride;
    while (a != 0) {
        int t = g % a;
        g = a;
        a = t;
    }
    int period = accum_len / g;

    int matches = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    const size_t vlmax = __riscv_vsetvlmax_e32m1();

    for (int i = 0; i < length; i += stride) {
        int vi = data[i];
        for (int j = i + stride; j < length; j += stride) {
            int sum2 = vi + data[j];
            for (int k = j + stride; k < length; k += stride) {
                int sum3 = sum2 + data[k];
                int l_start = k + stride;
                if (l_start >= length) {
                    continue;
                }

                int l_count = (length - l_start + stride - 1) / stride;
                if (period == 1) {
                    int slot = (i + j + k + l_start) % accum_len;
                    int t = 0;
                    int remaining = l_count;

                    vint32m1_t vadd_acc = __riscv_vmv_v_x_i32m1(0, vlmax);
                    vint32m1_t vmatch_acc = __riscv_vmv_v_x_i32m1(0, vlmax);

                    for (; remaining >= (int)vlmax; remaining -= (int)vlmax, t += (int)vlmax) {
                        const int *base = data + l_start + t * stride;
                        vint32m1_t vvals = __riscv_vlse32_v_i32m1(base, byte_stride, vlmax);
                        vint32m1_t vtot = __riscv_vadd_vx_i32m1(vvals, sum3, vlmax);

                        vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vtot, target, vlmax);
                        vbool32_t mlt = __riscv_vmslt_vx_i32m1_b32(vtot, target, vlmax);

                        vint32m1_t vdiff = __riscv_vrsub_vx_i32m1(vtot, target, vlmax);
                        vint32m1_t vcontrib = __riscv_vmv_v_x_i32m1(0, vlmax);
                        vcontrib = __riscv_vmerge_vvm_i32m1(vcontrib, vdiff, mlt, vlmax);
                        vcontrib = __riscv_vmerge_vxm_i32m1(vcontrib, 1, meq, vlmax);

                        vadd_acc = __riscv_vadd_vv_i32m1(vadd_acc, vcontrib, vlmax);

                        vint32m1_t vinc = __riscv_vmv_v_x_i32m1(0, vlmax);
                        vinc = __riscv_vmerge_vxm_i32m1(vinc, 1, meq, vlmax);
                        vmatch_acc = __riscv_vadd_vv_i32m1(vmatch_acc, vinc, vlmax);
                    }

                    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
                    int add_sum = __riscv_vmv_x_s_i32m1_i32(
                        __riscv_vredsum_vs_i32m1_i32m1(vadd_acc, vzero, vlmax));
                    int match_sum = __riscv_vmv_x_s_i32m1_i32(
                        __riscv_vredsum_vs_i32m1_i32m1(vmatch_acc, vzero, vlmax));

                    for (int lane = t; lane < l_count; ++lane) {
                        int l = l_start + lane * stride;
                        int total = sum3 + data[l];
                        if (total == target) {
                            ++match_sum;
                            add_sum += 1;
                        } else if (total < target) {
                            add_sum += (target - total);
                        }
                    }

                    accum[slot] += add_sum;
                    matches += match_sum;
                    continue;
                }

                size_t chunk = vlmax;
                if ((size_t)period < chunk) {
                    chunk = (size_t)period;
                }

                vint32m1_t vmatch_acc = __riscv_vmv_v_x_i32m1(0, chunk);

                int t = 0;
                int remaining = l_count;
                for (; remaining >= (int)chunk; remaining -= (int)chunk, t += (int)chunk) {
                    const int *base = data + l_start + t * stride;
                    vint32m1_t vvals = __riscv_vlse32_v_i32m1(base, byte_stride, chunk);
                    vint32m1_t vtot = __riscv_vadd_vx_i32m1(vvals, sum3, chunk);

                    vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vtot, target, chunk);
                    vbool32_t mlt = __riscv_vmslt_vx_i32m1_b32(vtot, target, chunk);

                    vint32m1_t vdiff = __riscv_vrsub_vx_i32m1(vtot, target, chunk);
                    vint32m1_t vcontrib = __riscv_vmv_v_x_i32m1(0, chunk);
                    vcontrib = __riscv_vmerge_vvm_i32m1(vcontrib, vdiff, mlt, chunk);
                    vcontrib = __riscv_vmerge_vxm_i32m1(vcontrib, 1, meq, chunk);

                    uint32_t base_sum = (uint32_t)(i + j + k + l_start + t * stride);
                    vuint32m1_t vid = __riscv_vid_v_u32m1(chunk);
                    vuint32m1_t vstep = __riscv_vmul_vx_u32m1(vid, (uint32_t)stride, chunk);
                    vuint32m1_t vsum = __riscv_vadd_vx_u32m1(vstep, base_sum, chunk);
                    vuint32m1_t vslot = __riscv_vremu_vx_u32m1(vsum, (uint32_t)accum_len, chunk);
                    vuint32m1_t vbyte = __riscv_vsll_vx_u32m1(vslot, 2, chunk);

                    vint32m1_t vold =
                        __riscv_vluxei32_v_i32m1((const int32_t *)accum, vbyte, chunk);
                    vint32m1_t vnew = __riscv_vadd_vv_i32m1(vold, vcontrib, chunk);
                    __riscv_vsuxei32_v_i32m1((int32_t *)accum, vbyte, vnew, chunk);

                    vint32m1_t vinc = __riscv_vmv_v_x_i32m1(0, chunk);
                    vinc = __riscv_vmerge_vxm_i32m1(vinc, 1, meq, chunk);
                    vmatch_acc = __riscv_vadd_vv_i32m1(vmatch_acc, vinc, chunk);
                }

                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, chunk);
                int match_sum = __riscv_vmv_x_s_i32m1_i32(
                    __riscv_vredsum_vs_i32m1_i32m1(vmatch_acc, vzero, chunk));

                for (int lane = t; lane < l_count; ++lane) {
                    int l = l_start + lane * stride;
                    int total = sum3 + data[l];
                    int slot = (i + j + k + l) % accum_len;
                    if (total == target) {
                        ++match_sum;
                        accum[slot] += 1;
                    } else if (total < target) {
                        accum[slot] += (target - total);
                    }
                }

                matches += match_sum;
            }
        }
    }

    return matches;
}
