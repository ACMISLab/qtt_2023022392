/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3779
 * Dataset record id: teacher::codenet_9154af53f397a3e0_variant_a::grounded_direct_v1
 * sample_id: codenet_9154af53f397a3e0_variant_a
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
int stride_gcd_conditional_update(int *arr, int len, int stride, int trigger) {
    if (arr == 0 || len <= 0 || stride <= 0) {
        return 0;
    }

    if (trigger < 0) {
        trigger = -trigger;
    }

    int idx = 0;
    int have_gcd = 0;
    int gcd_value = 0;

    while (idx < len) {
        int v = arr[idx * stride];
        if (v < 0) {
            v = -v;
        }

        if (v != 0) {
            if (!have_gcd) {
                gcd_value = v;
                have_gcd = 1;
            } else {
                int a = gcd_value;
                int b = v;
                while (a != 0 && b != 0) {
                    if (a > b) {
                        a = a - b;
                    } else {
                        b = b - a;
                    }
                }
                gcd_value = (a == 0) ? b : a;
            }

            if (gcd_value == 1) {
                break;
            }
        }

        idx++;
    }

    if (!have_gcd || gcd_value == 0) {
        return 0;
    }

    int updated = 0;
    idx = 0;
    while (idx < len) {
        int *p = arr + idx * stride;
        int value = *p;
        int magnitude = value < 0 ? -value : value;

        if (magnitude > trigger) {
            if (value > 0) {
                *p = value - gcd_value;
            } else if (value < 0) {
                *p = value + gcd_value;
            }
            updated++;
        }

        idx++;
    }

    return updated;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_gcd_conditional_update(int *arr, int len, int stride, int trigger)
{
    if (arr == 0 || len <= 0 || stride <= 0) {
        return 0;
    }

    if (trigger < 0) {
        trigger = -trigger;
    }

    int gcd_value = 0;

    for (int idx = 0; idx < len; ++idx) {
        int v = arr[idx * stride];
        if (v < 0) {
            v = -v;
        }

        if (v != 0) {
            if (gcd_value == 0) {
                gcd_value = v;
            } else {
                int a = gcd_value;
                int b = v;
                while (b != 0) {
                    int t = a % b;
                    a = b;
                    b = t;
                }
                gcd_value = a;
            }
            if (gcd_value == 1) {
                break;
            }
        }
    }

    if (gcd_value == 0) {
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)len);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    vint32m1_t vzero_i32 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vuint32m1_t vzero_u32 = __riscv_vmv_v_x_u32m1(0, vlmax);
    vuint32m1_t vupdates = vzero_u32;

    for (int idx = 0; idx < len; idx += (int)vlmax) {
        size_t remaining = (size_t)(len - idx);
        vbool32_t active = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)remaining, vlmax);

        int32_t *base = (int32_t *)(arr + (ptrdiff_t)idx * (ptrdiff_t)stride);
        vint32m1_t v = __riscv_vlse32_v_i32m1_m(active, (const int32_t *)base, byte_stride, vlmax);
        v = __riscv_vmerge_vxm_i32m1(v, 0, __riscv_vmnot_m_b32(active, vlmax), vlmax);

        vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(v, 0, vlmax);
        vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(v, __riscv_vneg_v_i32m1(v, vlmax), mneg, vlmax);

        vbool32_t mgt = __riscv_vmsgt_vx_i32m1_b32(vabs, trigger, vlmax);
        mgt = __riscv_vmand_mm_b32(mgt, active, vlmax);

        vbool32_t mpos = __riscv_vmsgt_vx_i32m1_b32(v, 0, vlmax);
        vbool32_t mnegv = __riscv_vmslt_vx_i32m1_b32(v, 0, vlmax);

        vbool32_t mpos_upd = __riscv_vmand_mm_b32(mgt, mpos, vlmax);
        vbool32_t mneg_upd = __riscv_vmand_mm_b32(mgt, mnegv, vlmax);

        vint32m1_t vsub = __riscv_vadd_vx_i32m1(v, -gcd_value, vlmax);
        vint32m1_t vadd = __riscv_vadd_vx_i32m1(v, gcd_value, vlmax);

        vint32m1_t vnew = __riscv_vmerge_vvm_i32m1(v, vsub, mpos_upd, vlmax);
        vnew = __riscv_vmerge_vvm_i32m1(vnew, vadd, mneg_upd, vlmax);

        __riscv_vsse32_v_i32m1_m(mgt, base, byte_stride, vnew, vlmax);

        vuint32m1_t vinc = __riscv_vmerge_vxm_u32m1(vzero_u32, 1u, mgt, vlmax);
        vupdates = __riscv_vadd_vv_u32m1(vupdates, vinc, vlmax);
    }

    vuint32m1_t red = __riscv_vredsum_vs_u32m1_u32m1(vupdates, __riscv_vmv_v_x_u32m1(0, 1), vlmax);
    uint32_t updated = 0;
    __riscv_vse32_v_u32m1(&updated, red, 1);
    return (int)updated;
}
