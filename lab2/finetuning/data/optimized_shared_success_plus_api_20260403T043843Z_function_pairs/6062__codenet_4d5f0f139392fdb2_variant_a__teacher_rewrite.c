/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6062
 * Dataset record id: teacher::codenet_4d5f0f139392fdb2_variant_a::whitelist_strict_v1
 * sample_id: codenet_4d5f0f139392fdb2_variant_a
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
long long reduce_lcm_stride(const int *a, const int *b, int *out, int n, int stride, int cap) {
    int i;
    long long total = 0;

    if (!a || !b || !out || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    i = 0;
    while (i < n) {
        int av = *(a + i);
        int bv = *(b + i);
        int lcm = 0;

        if (av < 0) {
            av = -av;
        }
        if (bv < 0) {
            bv = -bv;
        }

        if (av == 0 || bv == 0) {
            lcm = 0;
        } else if (av < bv) {
            lcm = bv;
            while (lcm % av != 0) {
                lcm += bv;
                if (cap > 0 && lcm > cap) {
                    lcm = cap;
                    break;
                }
            }
        } else {
            lcm = av;
            while (lcm % bv != 0) {
                lcm += av;
                if (cap > 0 && lcm > cap) {
                    lcm = cap;
                    break;
                }
            }
        }

        if (cap > 0 && lcm > cap) {
            out[i] = cap;
        } else if (((i / stride) & 1) && lcm > 1) {
            out[i] = lcm - 1;
        } else {
            out[i] = lcm;
        }

        total += out[i];
        i += stride;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long reduce_lcm_stride(const int *a, const int *b, int *out, int n, int stride, int cap) {
    if (!a || !b || !out || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    const int steps = (n + stride - 1) / stride;
    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    __riscv_vsetvl_e64m2(vlmax);
    vint64m2_t total_acc = __riscv_vmv_v_x_i64m2(0, vlmax);

    int base_step = 0;
    for (; base_step + (int)vlmax <= steps; base_step += (int)vlmax) {
        __riscv_vsetvl_e32m1(vlmax);

        const ptrdiff_t base_idx = (ptrdiff_t)base_step * (ptrdiff_t)stride;
        const int *ap = a + base_idx;
        const int *bp = b + base_idx;
        int *op = out + base_idx;

        vint32m1_t va0 = __riscv_vlse32_v_i32m1(ap, byte_stride, vlmax);
        vint32m1_t vb0 = __riscv_vlse32_v_i32m1(bp, byte_stride, vlmax);

        vint32m1_t sa = __riscv_vsra_vx_i32m1(va0, 31, vlmax);
        vint32m1_t sb = __riscv_vsra_vx_i32m1(vb0, 31, vlmax);
        vint32m1_t va = __riscv_vsub_vv_i32m1(__riscv_vxor_vv_i32m1(va0, sa, vlmax), sa, vlmax);
        vint32m1_t vb = __riscv_vsub_vv_i32m1(__riscv_vxor_vv_i32m1(vb0, sb, vlmax), sb, vlmax);

        vint32m1_t ga = va;
        vint32m1_t gb = vb;
        for (int it = 0; it < 64; ++it) {
            vbool32_t mb = __riscv_vmsne_vx_i32m1_b32(gb, 0, vlmax);
            vint32m1_t rem = __riscv_vrem_vv_i32m1(ga, gb, vlmax);
            ga = __riscv_vmerge_vvm_i32m1(ga, gb, mb, vlmax);
            gb = __riscv_vmerge_vvm_i32m1(gb, rem, mb, vlmax);
        }

        vint32m1_t q = __riscv_vdiv_vv_i32m1(va, ga, vlmax);
        vint32m1_t lcm_value = __riscv_vmul_vv_i32m1(q, vb, vlmax);
        vbool32_t lcm_gt_cap = __riscv_vmsne_vv_i32m1_b32(va, va, vlmax);

        if (cap > 0) {
            vint32m1_t capv = __riscv_vmv_v_x_i32m1(cap, vlmax);
            vint32m1_t cap_div_b = __riscv_vdiv_vv_i32m1(capv, vb, vlmax);
            vbool32_t vb_nz = __riscv_vmsne_vx_i32m1_b32(vb, 0, vlmax);
            vbool32_t mclamp = __riscv_vmsgt_vv_i32m1_b32(q, cap_div_b, vlmax);
            mclamp = __riscv_vmand_mm_b32(mclamp, vb_nz, vlmax);
            lcm_value = __riscv_vmerge_vxm_i32m1(lcm_value, cap, mclamp, vlmax);

            vint32m1_t vmin = __riscv_vmin_vv_i32m1(va, vb, vlmax);
            vint32m1_t vmax = __riscv_vmax_vv_i32m1(va, vb, vlmax);
            vbool32_t nonzero = __riscv_vmand_mm_b32(__riscv_vmsne_vx_i32m1_b32(va, 0, vlmax),
                                                     __riscv_vmsne_vx_i32m1_b32(vb, 0, vlmax), vlmax);
            vbool32_t max_gt = __riscv_vmsgt_vx_i32m1_b32(vmax, cap, vlmax);
            vbool32_t big = __riscv_vmand_mm_b32(nonzero, max_gt, vlmax);
            vint32m1_t r = __riscv_vrem_vv_i32m1(vmax, vmin, vlmax);
            vbool32_t div = __riscv_vmseq_vx_i32m1_b32(r, 0, vlmax);
            vbool32_t big_div = __riscv_vmand_mm_b32(big, div, vlmax);

            lcm_value = __riscv_vmerge_vvm_i32m1(lcm_value, vmax, big_div, vlmax);
            lcm_gt_cap = big_div;
        }

        vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
        vuint32m1_t stepv = __riscv_vadd_vx_u32m1(vid, (unsigned)base_step, vlmax);
        vuint32m1_t step_par = __riscv_vand_vx_u32m1(stepv, 1u, vlmax);
        vbool32_t odd = __riscv_vmsne_vx_u32m1_b32(step_par, 0, vlmax);
        vbool32_t gt1 = __riscv_vmsgt_vx_i32m1_b32(lcm_value, 1, vlmax);

        vbool32_t sub = __riscv_vmand_mm_b32(odd, gt1, vlmax);
        if (cap > 0) {
            sub = __riscv_vmand_mm_b32(sub, __riscv_vmnot_m_b32(lcm_gt_cap, vlmax), vlmax);
        }

        vint32m1_t outv = lcm_value;
        if (cap > 0) {
            outv = __riscv_vmerge_vxm_i32m1(outv, cap, lcm_gt_cap, vlmax);
        }
        vint32m1_t outm1 = __riscv_vsub_vx_i32m1(outv, 1, vlmax);
        outv = __riscv_vmerge_vvm_i32m1(outv, outm1, sub, vlmax);

        __riscv_vsse32_v_i32m1(op, byte_stride, outv, vlmax);

        vint64m2_t out64 = __riscv_vwmul_vx_i64m2(outv, 1, vlmax);
        __riscv_vsetvl_e64m2(vlmax);
        total_acc = __riscv_vadd_vv_i64m2(total_acc, out64, vlmax);
    }

    long long total = 0;
    if (vlmax != 0) {
        __riscv_vsetvl_e64m2(vlmax);
        vint64m1_t vinit = __riscv_vmv_v_x_i64m1(0, (size_t)1);
        vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(total_acc, vinit, vlmax);
        int64_t tmp = 0;
        __riscv_vse64_v_i64m1(&tmp, vred, (size_t)1);
        total = (long long)tmp;
    }

    for (int step = base_step; step < steps; ++step) {
        int i = step * stride;
        int av = a[i];
        int bv = b[i];

        if (av < 0) av = -av;
        if (bv < 0) bv = -bv;

        int lcm = 0;
        int lcm_gt = 0;
        if (av == 0 || bv == 0) {
            lcm = 0;
        } else {
            int mn = (av < bv) ? av : bv;
            int mx = (av < bv) ? bv : av;

            if (cap > 0 && mx > cap) {
                if (mx % mn == 0) {
                    lcm = mx;
                    lcm_gt = 1;
                } else {
                    lcm = cap;
                }
            } else {
                int x = av;
                int y = bv;
                while (y != 0) {
                    int t = x % y;
                    x = y;
                    y = t;
                }
                long long prod = (long long)(av / x) * (long long)bv;
                if (cap > 0 && prod > (long long)cap) {
                    lcm = cap;
                } else {
                    lcm = (int)prod;
                }
            }
        }

        if (cap > 0 && lcm_gt) {
            out[i] = cap;
        } else if ((step & 1) && lcm > 1) {
            out[i] = lcm - 1;
        } else {
            out[i] = lcm;
        }
        total += (long long)out[i];
    }

    return total;
}
