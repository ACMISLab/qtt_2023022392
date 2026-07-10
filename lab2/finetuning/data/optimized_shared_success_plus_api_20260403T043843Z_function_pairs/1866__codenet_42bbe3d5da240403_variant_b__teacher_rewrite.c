/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1866
 * Dataset record id: teacher::codenet_42bbe3d5da240403_variant_b::grounded_direct_v1
 * sample_id: codenet_42bbe3d5da240403_variant_b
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
void build_neighbor_count_map(const int *grid, int rows, int cols, int *neighbor_count) {
    for (int i = 0; i < rows * cols; ++i) {
        neighbor_count[i] = 0;
    }

    for (int r = 1; r < rows - 1; ++r) {
        for (int c = 1; c < cols - 1; ++c) {
            int idx = r * cols + c;
            if (grid[idx] == 0) {
                continue;
            }

            int sum = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int base = (r + dr) * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    if (dr == 0 && dc == 0) {
                        continue;
                    }
                    sum += (grid[base + (c + dc)] != 0);
                }
            }
            neighbor_count[idx] = sum;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void build_neighbor_count_map(const int *grid, int rows, int cols, int *neighbor_count)
{
    int total = rows * cols;
    for (int i = 0; i < total; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(neighbor_count + i, vzero, vl);
        i += (int)vl;
    }

    if (rows < 3 || cols < 3) {
        return;
    }

    for (int r = 1; r < rows - 1; ++r) {
        const int base_up = (r - 1) * cols;
        const int base_mid = r * cols;
        const int base_dn = (r + 1) * cols;

        int c = 1;
        const int limit = cols - 1;
        while (c < limit) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(limit - c));
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);

            const int *up = grid + base_up + c;
            const int *mid = grid + base_mid + c;
            const int *dn = grid + base_dn + c;

            vint32m1_t v_up_l = __riscv_vle32_v_i32m1(up - 1, vl);
            vint32m1_t v_up_c = __riscv_vle32_v_i32m1(up + 0, vl);
            vint32m1_t v_up_r = __riscv_vle32_v_i32m1(up + 1, vl);

            vint32m1_t v_md_l = __riscv_vle32_v_i32m1(mid - 1, vl);
            vint32m1_t v_md_c = __riscv_vle32_v_i32m1(mid + 0, vl);
            vint32m1_t v_md_r = __riscv_vle32_v_i32m1(mid + 1, vl);

            vint32m1_t v_dn_l = __riscv_vle32_v_i32m1(dn - 1, vl);
            vint32m1_t v_dn_c = __riscv_vle32_v_i32m1(dn + 0, vl);
            vint32m1_t v_dn_r = __riscv_vle32_v_i32m1(dn + 1, vl);

            vbool32_t mcen = __riscv_vmsne_vx_i32m1_b32(v_md_c, 0, vl);

            vint32m1_t vcnt = vzero;
            vbool32_t m;
            m = __riscv_vmsne_vx_i32m1_b32(v_up_l, 0, vl);
            vcnt = __riscv_vadd_vv_i32m1(vcnt, __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl), vl);
            m = __riscv_vmsne_vx_i32m1_b32(v_up_c, 0, vl);
            vcnt = __riscv_vadd_vv_i32m1(vcnt, __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl), vl);
            m = __riscv_vmsne_vx_i32m1_b32(v_up_r, 0, vl);
            vcnt = __riscv_vadd_vv_i32m1(vcnt, __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl), vl);
            m = __riscv_vmsne_vx_i32m1_b32(v_md_l, 0, vl);
            vcnt = __riscv_vadd_vv_i32m1(vcnt, __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl), vl);
            m = __riscv_vmsne_vx_i32m1_b32(v_md_r, 0, vl);
            vcnt = __riscv_vadd_vv_i32m1(vcnt, __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl), vl);
            m = __riscv_vmsne_vx_i32m1_b32(v_dn_l, 0, vl);
            vcnt = __riscv_vadd_vv_i32m1(vcnt, __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl), vl);
            m = __riscv_vmsne_vx_i32m1_b32(v_dn_c, 0, vl);
            vcnt = __riscv_vadd_vv_i32m1(vcnt, __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl), vl);
            m = __riscv_vmsne_vx_i32m1_b32(v_dn_r, 0, vl);
            vcnt = __riscv_vadd_vv_i32m1(vcnt, __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl), vl);

            vcnt = __riscv_vmerge_vvm_i32m1(vzero, vcnt, mcen, vl);
            __riscv_vse32_v_i32m1(neighbor_count + base_mid + c, vcnt, vl);

            c += (int)vl;
        }
    }
}
