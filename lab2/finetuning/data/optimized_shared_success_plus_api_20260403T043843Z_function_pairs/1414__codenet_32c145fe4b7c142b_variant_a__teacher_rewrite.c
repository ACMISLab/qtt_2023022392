/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1414
 * Dataset record id: teacher::codenet_32c145fe4b7c142b_variant_a::grounded_direct_v1
 * sample_id: codenet_32c145fe4b7c142b_variant_a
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
int reduce_recent_counts(const int *keys, const int *counts, int n, int query_key, int step)
{
    if (keys == 0 || counts == 0 || n <= 0) {
        return 0;
    }
    if (step < 1) {
        step = 1;
    }

    int sum = 0;
    int matched = 0;
    for (int i = n - 1; i >= 0; i -= step) {
        int c = *(counts + i);
        if (*(keys + i) <= query_key) {
            sum += c;
            matched++;
            if (matched >= 4) {
                break;
            }
        } else if (matched > 0 && c > 0) {
            sum -= c / 2;
        }
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_recent_counts(const int *keys, const int *counts, int n, int query_key, int step)
{
    if (keys == 0 || counts == 0 || n <= 0) {
        return 0;
    }
    if (step < 1) {
        step = 1;
    }

    int sum = 0;

    int count = (n - 1) / step + 1;
    ptrdiff_t byte_stride = -(ptrdiff_t)step * (ptrdiff_t)sizeof(int);

    int first_pos = -1;
    int fourth_pos = -1;
    int match_total = 0;

    for (int processed = 0; processed < count && fourth_pos < 0; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - processed));

        const int32_t *kptr = (const int32_t *)(keys + (n - 1) - processed * step);
        vint32m1_t vk = __riscv_vlse32_v_i32m1(kptr, byte_stride, vl);
        vbool32_t mmatch = __riscv_vmsle_vx_i32m1_b32(vk, query_key, vl);

        if (first_pos < 0) {
            long idx = __riscv_vfirst_m_b32(mmatch, vl);
            if (idx >= 0) {
                first_pos = processed + (int)idx;
            }
        }

        int mcnt = (int)__riscv_vcpop_m_b32(mmatch, vl);
        if (mcnt != 0) {
            if (match_total + mcnt >= 4) {
                int need = 4 - match_total;
                vbool32_t tmp = mmatch;
                vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                long idx = -1;

                for (int t = 0; t < need; ++t) {
                    idx = __riscv_vfirst_m_b32(tmp, vl);
                    if (idx < 0) {
                        break;
                    }
                    if (t + 1 < need) {
                        vbool32_t mbit = __riscv_vmseq_vx_u32m1_b32(vid, (unsigned int)idx, vl);
                        tmp = __riscv_vmxor_mm_b32(tmp, mbit, vl);
                    }
                }

                if (idx >= 0) {
                    fourth_pos = processed + (int)idx;
                }
            }
            match_total += mcnt;
        }

        processed += (int)vl;
    }

    if (first_pos < 0) {
        return 0;
    }

    int end_pos = (fourth_pos >= 0) ? fourth_pos : (count - 1);
    int len = end_pos - first_pos + 1;
    if (len <= 0) {
        return 0;
    }

    size_t vl = __riscv_vsetvl_e32m1((size_t)len);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);

    int processed = 0;
    for (; processed + (int)vl <= len; processed += (int)vl) {
        const int32_t *kptr = (const int32_t *)(keys + (n - 1) - (first_pos + processed) * step);
        const int32_t *cptr = (const int32_t *)(counts + (n - 1) - (first_pos + processed) * step);

        vint32m1_t vk = __riscv_vlse32_v_i32m1(kptr, byte_stride, vl);
        vint32m1_t vc = __riscv_vlse32_v_i32m1(cptr, byte_stride, vl);

        vbool32_t mmatch = __riscv_vmsle_vx_i32m1_b32(vk, query_key, vl);
        vbool32_t mpos = __riscv_vmsgt_vx_i32m1_b32(vc, 0, vl);
        vbool32_t mnonmatch_pos = __riscv_vmand_mm_b32(mpos, __riscv_vmnot_m_b32(mmatch, vl), vl);

        vint32m1_t vcontrib = __riscv_vmv_v_x_i32m1(0, vl);
        vcontrib = __riscv_vmerge_vvm_i32m1(vcontrib, vc, mmatch, vl);

        vint32m1_t vhalf = __riscv_vsra_vx_i32m1(vc, 1, vl);
        vint32m1_t vneg_half = __riscv_vneg_v_i32m1(vhalf, vl);
        vcontrib = __riscv_vmerge_vvm_i32m1(vcontrib, vneg_half, mnonmatch_pos, vl);

        vacc = __riscv_vadd_vv_i32m1(vacc, vcontrib, vl);
    }

    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
    sum = (int)__riscv_vmv_x_s_i32m1_i32(vred);

    for (; processed < len; ++processed) {
        int idx = (n - 1) - (first_pos + processed) * step;
        int k = keys[idx];
        int c = counts[idx];
        if (k <= query_key) {
            sum += c;
        } else if (c > 0) {
            sum -= c / 2;
        }
    }

    return sum;
}
