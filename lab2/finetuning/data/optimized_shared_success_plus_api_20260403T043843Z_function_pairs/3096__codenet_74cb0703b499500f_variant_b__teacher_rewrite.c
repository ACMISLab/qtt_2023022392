/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3096
 * Dataset record id: teacher::codenet_74cb0703b499500f_variant_b::grounded_direct_v1
 * sample_id: codenet_74cb0703b499500f_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int max_8nbr_sum_except(const int *grid, int rows, int cols, int skip_r, int skip_c) {
    if (!grid || rows < 3 || cols < 3) {
        return 0;
    }

    int best = 0;
    int found = 0;

    for (int r = 1; r < rows - 1; ++r) {
        for (int c = 1; c < cols - 1; ++c) {
            if (r == skip_r && c == skip_c) {
                continue;
            }

            int sum = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                for (int dc = -1; dc <= 1; ++dc) {
                    if (dr == 0 && dc == 0) {
                        continue;
                    }
                    int rr = r + dr;
                    int cc = c + dc;
                    sum += grid[rr * cols + cc];
                }
            }

            if (!found || sum > best) {
                best = sum;
                found = 1;
            }
        }
    }

    return found ? best : 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int max_8nbr_sum_except(const int *grid, int rows, int cols, int skip_r, int skip_c)
{
    if (!grid || rows < 3 || cols < 3) {
        return 0;
    }

    const int32_t neg_inf = (int32_t)(-2147483647 - 1);
    int skip_interior = (skip_r > 0 && skip_r < rows - 1 && skip_c > 0 && skip_c < cols - 1);
    long long interior = (long long)(rows - 2) * (long long)(cols - 2) - (skip_interior ? 1LL : 0LL);
    if (interior <= 0) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)(cols - 2));
    vint32m1_t vbest = __riscv_vmv_v_x_i32m1(neg_inf, vlmax);

    for (int r = 1; r < rows - 1; ++r) {
        const int *top = grid + (r - 1) * cols;
        const int *mid = grid + r * cols;
        const int *bot = grid + (r + 1) * cols;

        int c = 1;
        const int c_end = cols - 1;
        while (c < c_end) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(c_end - c));

            vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);

            vint32m1_t vtop_l = __riscv_vle32_v_i32m1((const int32_t *)(top + c - 1), vl);
            vint32m1_t vtop_m = __riscv_vle32_v_i32m1((const int32_t *)(top + c), vl);
            vint32m1_t vtop_r = __riscv_vle32_v_i32m1((const int32_t *)(top + c + 1), vl);
            vint32m1_t vmid_l = __riscv_vle32_v_i32m1((const int32_t *)(mid + c - 1), vl);
            vint32m1_t vmid_r = __riscv_vle32_v_i32m1((const int32_t *)(mid + c + 1), vl);
            vint32m1_t vbot_l = __riscv_vle32_v_i32m1((const int32_t *)(bot + c - 1), vl);
            vint32m1_t vbot_m = __riscv_vle32_v_i32m1((const int32_t *)(bot + c), vl);
            vint32m1_t vbot_r = __riscv_vle32_v_i32m1((const int32_t *)(bot + c + 1), vl);

            vsum = __riscv_vadd_vv_i32m1(vsum, vtop_l, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vtop_m, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vtop_r, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vmid_l, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vmid_r, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vbot_l, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vbot_m, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vbot_r, vl);

            if (skip_interior && r == skip_r) {
                vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                vid = __riscv_vadd_vx_u32m1(vid, (uint32_t)c, vl);
                vbool32_t mskip = __riscv_vmseq_vx_u32m1_b32(vid, (uint32_t)skip_c, vl);
                vsum = __riscv_vmerge_vxm_i32m1(vsum, neg_inf, mskip, vl);
            }

            vbest = __riscv_vmax_vv_i32m1(vbest, vsum, vl);
            c += (int)vl;
        }
    }

    vint32m1_t vinit = __riscv_vmv_v_x_i32m1(neg_inf, 1);
    vint32m1_t vred = __riscv_vredmax_vs_i32m1_i32m1(vbest, vinit, vlmax);
    int32_t out[1];
    __riscv_vse32_v_i32m1(out, vred, 1);
    return (int)out[0];
}
