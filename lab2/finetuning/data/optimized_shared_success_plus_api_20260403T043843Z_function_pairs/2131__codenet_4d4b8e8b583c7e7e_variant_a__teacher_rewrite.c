/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2131
 * Dataset record id: teacher::codenet_4d4b8e8b583c7e7e_variant_a::grounded_direct_v1
 * sample_id: codenet_4d4b8e8b583c7e7e_variant_a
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
int stride_compact_reduce(const int *src, int n, int step, int gate, int *dst, int *balance_out)
{
    if (src == 0 || dst == 0 || balance_out == 0 || n <= 0 || step <= 0) {
        return -1;
    }

    int write_idx = 0;
    int read_idx = 0;
    int balance = 0;

    while (read_idx < n) {
        int v = *(src + read_idx);

        if (v >= gate) {
            dst[write_idx] = v - gate;
            balance += v - gate;
            write_idx += 1;
        } else {
            balance -= gate - v;
            if (write_idx > 0) {
                dst[write_idx - 1] += (gate - v) & 1;
            }
        }

        if (read_idx + 1 < n) {
            int next_v = src[read_idx + 1];
            if (next_v > v) {
                balance += next_v - v;
            }
        }

        read_idx += step;
    }

    *balance_out = balance;
    return write_idx;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_compact_reduce(const int *src, int n, int step, int gate, int *dst, int *balance_out)
{
    if (src == 0 || dst == 0 || balance_out == 0 || n <= 0 || step <= 0) {
        return -1;
    }

    int write_idx = 0;
    int read_idx = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)step * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    while (read_idx < n) {
        int remaining_iters = (n - 1 - read_idx) / step + 1;
        size_t vl = __riscv_vsetvl_e32m1((size_t)remaining_iters);

        vint32m1_t vv = __riscv_vlse32_v_i32m1(src + read_idx, byte_stride, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, __riscv_vsub_vx_i32m1(vv, gate, vl), vl);

        size_t vl_next = 0;
        if (read_idx + 1 < n) {
            int next_total = (n - 2 - read_idx) / step + 1;
            if (next_total > 0) {
                vl_next = (size_t)next_total;
                if (vl_next > vl) {
                    vl_next = vl;
                }
            }
        }
        if (vl_next > 0) {
            vint32m1_t vnext = __riscv_vlse32_v_i32m1(src + read_idx + 1, byte_stride, vl_next);
            vbool32_t m_gt = __riscv_vmsgt_vv_i32m1_b32(vnext, vv, vl_next);
            vacc = __riscv_vadd_vv_i32m1_m(m_gt, vacc, __riscv_vsub_vv_i32m1(vnext, vv, vl_next), vl_next);
        }

        vbool32_t m_ge = __riscv_vmsge_vx_i32m1_b32(vv, gate, vl);
        size_t pop = __riscv_vcpop_m_b32(m_ge, vl);

        vint32m1_t outv = __riscv_vsub_vx_i32m1(vv, gate, vl);
        vint32m1_t zeros = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t head = __riscv_vmerge_vxm_i32m1(zeros, 1, m_ge, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t rev_idx =
            __riscv_vsub_vv_u32m1(__riscv_vmv_v_x_u32m1((unsigned int)(vl - 1), vl), vid, vl);

        vbool32_t m_success = m_ge;

        vint32m1_t d = __riscv_vsub_vv_i32m1(__riscv_vmv_v_x_i32m1(gate, vl), vv, vl);
        vint32m1_t parity = __riscv_vand_vx_i32m1(d, 1, vl);
        parity = __riscv_vmerge_vxm_i32m1(parity, 0, m_success, vl);

        vint32m1_t p_rev = __riscv_vrgather_vv_i32m1(parity, rev_idx, vl);
        vint32m1_t head_rev = __riscv_vrgather_vv_i32m1(head, rev_idx, vl);

        vbool32_t m_lane0 = __riscv_vmseq_vx_u32m1_b32(vid, 0, vl);
        head_rev = __riscv_vmerge_vxm_i32m1(head_rev, 1, m_lane0, vl);

        vint32m1_t val = p_rev;
        vint32m1_t hdr = head_rev;
        for (size_t offset = 1; offset < vl; offset <<= 1) {
            vint32m1_t val_shift = __riscv_vslideup_vx_i32m1(zeros, val, offset, vl);
            vint32m1_t hdr_shift = __riscv_vslideup_vx_i32m1(zeros, hdr, offset, vl);
            vbool32_t m_nohead = __riscv_vmseq_vx_i32m1_b32(hdr, 0, vl);
            val = __riscv_vadd_vv_i32m1_m(m_nohead, val, val_shift, vl);
            hdr = __riscv_vor_vv_i32m1(hdr, hdr_shift, vl);
        }

        int head_parity = __riscv_vmv_x_s_i32m1_i32(__riscv_vslidedown_vx_i32m1(val, vl - 1, vl));
        if (head_parity != 0 && write_idx > 0) {
            dst[write_idx - 1] += head_parity;
        }

        if (pop != 0) {
            vint32m1_t add_rev = __riscv_vslideup_vx_i32m1(zeros, val, 1, vl);
            vint32m1_t add = __riscv_vrgather_vv_i32m1(add_rev, rev_idx, vl);
            vint32m1_t out_store = __riscv_vadd_vv_i32m1(outv, add, vl);
            vint32m1_t out_comp = __riscv_vcompress_vm_i32m1(out_store, m_ge, vl);
            __riscv_vse32_v_i32m1(dst + write_idx, out_comp, pop);
            write_idx += (int)pop;
        }

        read_idx += (int)vl * step;
    }

    int balance = __riscv_vmv_x_s_i32m1_i32(
        __riscv_vredsum_vs_i32m1_i32m1(vacc, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax));
    *balance_out = balance;
    return write_idx;
}
