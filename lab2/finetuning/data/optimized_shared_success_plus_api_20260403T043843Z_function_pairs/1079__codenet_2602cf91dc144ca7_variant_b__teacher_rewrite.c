/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1079
 * Dataset record id: teacher::codenet_2602cf91dc144ca7_variant_b::grounded_direct_v1
 * sample_id: codenet_2602cf91dc144ca7_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: mat2d_int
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
long long count_increasing_neighbor_paths_sum(const int *grid, int rows, int cols, int steps, int target_sum) {
    if (grid == 0 || rows <= 0 || cols <= 0 || steps <= 0) {
        return 0;
    }

    enum { MAX_STACK = 65536 };

    struct PathState {
        short r;
        short c;
        short len;
        int last;
        int sum;
    };

    struct PathState stack[MAX_STACK];
    const int dr[4] = { -1, 1, 0, 0 };
    const int dc[4] = { 0, 0, -1, 1 };
    long long total = 0;

    for (int sr = 0; sr < rows; ++sr) {
        for (int sc = 0; sc < cols; ++sc) {
            int top = 0;
            int start = grid[sr * cols + sc];
            stack[top++] = (struct PathState){ (short)sr, (short)sc, 1, start, start };

            while (top > 0) {
                struct PathState cur = stack[--top];

                if (cur.len == steps) {
                    if (cur.sum == target_sum) {
                        ++total;
                    }
                    continue;
                }

                for (int d = 0; d < 4; ++d) {
                    int nr = cur.r + dr[d];
                    int nc = cur.c + dc[d];

                    if (nr < 0 || nr >= rows || nc < 0 || nc >= cols) {
                        continue;
                    }

                    int v = grid[nr * cols + nc];
                    if (v <= cur.last) {
                        continue;
                    }

                    if (top >= MAX_STACK) {
                        return -1;
                    }

                    stack[top++] = (struct PathState){
                        (short)nr,
                        (short)nc,
                        (short)(cur.len + 1),
                        v,
                        cur.sum + v
                    };
                }
            }
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long count_increasing_neighbor_paths_sum(const int *grid, int rows, int cols, int steps, int target_sum)
{
    if (grid == 0 || rows <= 0 || cols <= 0 || steps <= 0) {
        return 0;
    }

    const int MAX_STACK = 65536;
    int32_t stack_r[65536];
    int32_t stack_c[65536];
    int32_t stack_len[65536];
    int32_t stack_last[65536];
    int32_t stack_sum[65536];

    if (steps == 1) {
        const long long total_cells = (long long)rows * (long long)cols;
        if (total_cells <= 0) {
            return 0;
        }

        const size_t vlmax = __riscv_vsetvlmax_e32m1();
        const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
        const vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

        const int32_t *g = (const int32_t *)grid;
        for (long long idx = 0; idx < total_cells; idx += (long long)vlmax) {
            long long remaining = total_cells - idx;
            uint32_t chunk = (remaining < (long long)vlmax) ? (uint32_t)remaining : (uint32_t)vlmax;
            const vbool32_t m_active = __riscv_vmsltu_vx_u32m1_b32(vid, chunk, vlmax);
            const vint32m1_t v = __riscv_vle32_v_i32m1_m(m_active, g + idx, vlmax);
            const vbool32_t m_eq = __riscv_vmseq_vx_i32m1_b32(v, (int32_t)target_sum, vlmax);
            const vbool32_t m_hit = __riscv_vmand_mm_b32(m_active, m_eq, vlmax);

            const vint32m1_t vone = __riscv_vmerge_vxm_i32m1(vzero32, 1, m_hit, vlmax);
            const vint64m2_t vone_w = __riscv_vwadd_vx_i64m2(vone, 0, vlmax);
            vacc = __riscv_vadd_vv_i64m2(vacc, vone_w, vlmax);
        }

        const vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, vlmax);
        const vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero64, vlmax);
        return (long long)__riscv_vmv_x_s_i64m1_i64(vred);
    }

    const int32_t dr_arr[4] = { -1, 1, 0, 0 };
    const int32_t dc_arr[4] = { 0, 0, -1, 1 };

    const size_t vl4 = __riscv_vsetvl_e32m1(4);
    const vint32m1_t vdr = __riscv_vle32_v_i32m1(dr_arr, vl4);
    const vint32m1_t vdc = __riscv_vle32_v_i32m1(dc_arr, vl4);
    const vuint32m1_t vzero_u = __riscv_vmv_v_x_u32m1(0, vl4);

    const size_t vlt = __riscv_vsetvlmax_e64m1();
    const vuint64m1_t vidt = __riscv_vid_v_u64m1(vlt);
    vint64m1_t vtotal = __riscv_vmv_v_x_i64m1(0, vlt);
    uint64_t lane = 0;

    for (int sr = 0; sr < rows; ++sr) {
        for (int sc = 0; sc < cols; ++sc) {
            int top = 0;
            int start = grid[sr * cols + sc];

            stack_r[top] = sr;
            stack_c[top] = sc;
            stack_len[top] = 1;
            stack_last[top] = start;
            stack_sum[top] = start;
            ++top;

            while (top > 0) {
                --top;
                const int cur_r = stack_r[top];
                const int cur_c = stack_c[top];
                const int cur_len = stack_len[top];
                const int cur_last = stack_last[top];
                const int cur_sum = stack_sum[top];

                if (cur_len == steps) {
                    if (cur_sum == target_sum) {
                        const vbool64_t mpos = __riscv_vmseq_vx_u64m1_b64(vidt, lane, vlt);
                        vtotal = __riscv_vadd_vx_i64m1_m(mpos, vtotal, 1, vlt);
                        lane++;
                        if (lane >= (uint64_t)vlt) {
                            lane = 0;
                        }
                    }
                    continue;
                }

                const vint32m1_t vnr = __riscv_vadd_vx_i32m1(vdr, (int32_t)cur_r, vl4);
                const vint32m1_t vnc = __riscv_vadd_vx_i32m1(vdc, (int32_t)cur_c, vl4);

                const vbool32_t mr0 = __riscv_vmsge_vx_i32m1_b32(vnr, 0, vl4);
                const vbool32_t mr1 = __riscv_vmslt_vx_i32m1_b32(vnr, (int32_t)rows, vl4);
                const vbool32_t mc0 = __riscv_vmsge_vx_i32m1_b32(vnc, 0, vl4);
                const vbool32_t mc1 = __riscv_vmslt_vx_i32m1_b32(vnc, (int32_t)cols, vl4);

                const vbool32_t m_inb_r = __riscv_vmand_mm_b32(mr0, mr1, vl4);
                const vbool32_t m_inb_c = __riscv_vmand_mm_b32(mc0, mc1, vl4);
                const vbool32_t m_inb = __riscv_vmand_mm_b32(m_inb_r, m_inb_c, vl4);

                const vint32m1_t vidx_i =
                    __riscv_vadd_vv_i32m1(__riscv_vmul_vx_i32m1(vnr, (int32_t)cols, vl4), vnc, vl4);
                const vuint32m1_t vidx_u = __riscv_vreinterpret_v_i32m1_u32m1(vidx_i);
                const vuint32m1_t vidx_safe = __riscv_vmerge_vvm_u32m1(vzero_u, vidx_u, m_inb, vl4);
                const vuint32m1_t voff = __riscv_vsll_vx_u32m1(vidx_safe, 2, vl4);
                const vint32m1_t vval = __riscv_vluxei32_v_i32m1((const int32_t *)grid, voff, vl4);

                const vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(vval, (int32_t)cur_last, vl4);
                const vbool32_t m_ok = __riscv_vmand_mm_b32(m_inb, m_gt, vl4);

                const size_t nsel = __riscv_vcpop_m_b32(m_ok, vl4);
                if (nsel != 0) {
                    if (top + (int)nsel > MAX_STACK) {
                        return -1;
                    }

                    const vint32m1_t vnr_p = __riscv_vcompress_vm_i32m1(vnr, m_ok, vl4);
                    const vint32m1_t vnc_p = __riscv_vcompress_vm_i32m1(vnc, m_ok, vl4);
                    const vint32m1_t vval_p = __riscv_vcompress_vm_i32m1(vval, m_ok, vl4);
                    const vint32m1_t vsum_next = __riscv_vadd_vx_i32m1(vval, (int32_t)cur_sum, vl4);
                    const vint32m1_t vsum_p = __riscv_vcompress_vm_i32m1(vsum_next, m_ok, vl4);
                    const vint32m1_t vlen_p = __riscv_vmv_v_x_i32m1((int32_t)(cur_len + 1), vl4);

                    __riscv_vse32_v_i32m1(stack_r + top, vnr_p, nsel);
                    __riscv_vse32_v_i32m1(stack_c + top, vnc_p, nsel);
                    __riscv_vse32_v_i32m1(stack_len + top, vlen_p, nsel);
                    __riscv_vse32_v_i32m1(stack_last + top, vval_p, nsel);
                    __riscv_vse32_v_i32m1(stack_sum + top, vsum_p, nsel);

                    top += (int)nsel;
                }
            }
        }
    }

    const vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vlt);
    const vint64m1_t vred = __riscv_vredsum_vs_i64m1_i64m1(vtotal, vzero, vlt);
    return (long long)__riscv_vmv_x_s_i64m1_i64(vred);
}
