/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3711
 * Dataset record id: teacher::codenet_8e94d95ea367b1c3_variant_a::grounded_direct_v1
 * sample_id: codenet_8e94d95ea367b1c3_variant_a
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
int best_strided_gain(const int *x, int n, int stride, int trigger, int reward) {
    if (x == 0 || n <= 1) {
        return 0;
    }
    if (stride < 1) {
        stride = 1;
    }

    int best = -2147483647 - 1;

    for (int base = 0; base < stride && base < n; ++base) {
        int min_seen = x[base];
        for (int i = base + stride; i < n; i += stride) {
            int cur = x[i];
            int gain = cur - min_seen;

            if (cur > trigger) {
                gain += reward;
            }
            if (gain > best) {
                best = gain;
            }
            if (cur < min_seen) {
                min_seen = cur;
            }
        }
    }

    if (best == (-2147483647 - 1)) {
        return 0;
    }
    return best;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int best_strided_gain(const int *x, int n, int stride, int trigger, int reward)
{
    if (x == 0 || n <= 1) {
        return 0;
    }
    if (stride < 1) {
        stride = 1;
    }

    int best = -2147483647 - 1;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int base = 0; base < stride && base < n; ++base) {
        int min_seen = x[base];
        int seq_len = (n - 1 - base) / stride;
        if (seq_len <= 0) {
            continue;
        }

        size_t vlmax = __riscv_vsetvl_e32m1((size_t)seq_len);
        vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
        vint32m1_t best_acc = __riscv_vmv_v_x_i32m1(-2147483647 - 1, vlmax);
        vint32m1_t vfill_max = __riscv_vmv_v_x_i32m1(2147483647, vlmax);

        int processed = 0;
        const int *base_ptr = x + base + stride;
        while (processed < seq_len) {
            int remaining = seq_len - processed;
            int rem = remaining < (int)vlmax ? remaining : (int)vlmax;
            vbool32_t mask_active = __riscv_vmsltu_vx_u32m1_b32(vid, (size_t)rem, vlmax);
            vbool32_t mask_inactive = __riscv_vmnot_m_b32(mask_active, vlmax);

            const int *ptr = base_ptr + (ptrdiff_t)processed * (ptrdiff_t)stride;
            vint32m1_t vcur = __riscv_vlse32_v_i32m1_m(mask_active, ptr, byte_stride, vlmax);
            vcur = __riscv_vmerge_vxm_i32m1(vcur, 2147483647, mask_inactive, vlmax);

            vint32m1_t vprefix = vcur;
            for (size_t off = 1; off < vlmax; off <<= 1) {
                vint32m1_t vsh = __riscv_vslideup_vx_i32m1(vprefix, vprefix, off, vlmax);
                vprefix = __riscv_vmin_vv_i32m1(vprefix, vsh, vlmax);
            }

            vint32m1_t vprev = __riscv_vslideup_vx_i32m1(vprefix, vprefix, 1, vlmax);
            vbool32_t mask0 = __riscv_vmseq_vx_u32m1_b32(vid, 0, vlmax);
            vprev = __riscv_vmerge_vxm_i32m1(vprev, 2147483647, mask0, vlmax);

            vint32m1_t vminprev = __riscv_vmv_v_x_i32m1(min_seen, vlmax);
            vminprev = __riscv_vmin_vv_i32m1(vminprev, vprev, vlmax);

            vint32m1_t vgain = __riscv_vsub_vv_i32m1(vcur, vminprev, vlmax);

            vbool32_t mtrig = __riscv_vmsgt_vx_i32m1_b32(vcur, trigger, vlmax);
            vbool32_t mrew = __riscv_vmand_mm_b32(mask_active, mtrig, vlmax);
            vint32m1_t vgain_plus = __riscv_vadd_vx_i32m1(vgain, reward, vlmax);
            vgain = __riscv_vmerge_vvm_i32m1(vgain, vgain_plus, mrew, vlmax);
            vgain = __riscv_vmerge_vxm_i32m1(vgain, -2147483647 - 1, mask_inactive, vlmax);

            best_acc = __riscv_vmax_vv_i32m1(best_acc, vgain, vlmax);

            vint32m1_t vlast = __riscv_vslidedown_vx_i32m1(vprefix, (size_t)(rem - 1), vlmax);
            int block_min = __riscv_vmv_x_s_i32m1_i32(vlast);
            if (block_min < min_seen) {
                min_seen = block_min;
            }

            processed += rem;
        }

        vint32m1_t vbest_init = __riscv_vmv_v_x_i32m1(-2147483647 - 1, vlmax);
        vint32m1_t vbest_red = __riscv_vredmax_vs_i32m1_i32m1(best_acc, vbest_init, vlmax);
        int best_base = __riscv_vmv_x_s_i32m1_i32(vbest_red);
        if (best_base > best) {
            best = best_base;
        }
    }

    if (best == (-2147483647 - 1)) {
        return 0;
    }
    return best;
}
