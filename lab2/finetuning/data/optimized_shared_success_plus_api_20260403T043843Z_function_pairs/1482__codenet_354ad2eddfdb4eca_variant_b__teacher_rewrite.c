/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1482
 * Dataset record id: teacher::codenet_354ad2eddfdb4eca_variant_b::grounded_direct_v1
 * sample_id: codenet_354ad2eddfdb4eca_variant_b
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
int blocked_neighborhood_score(int rows, int cols, const int src[rows][cols], int dst[rows][cols]) {
    if (rows <= 0 || cols <= 0) {
        return -1;
    }

    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            dst[r][c] = 0;
            c++;
        }
        r++;
    }

    if (rows < 3 || cols < 3) {
        return 0;
    }

    const int block_h = 8;
    const int block_w = 8;

    int br = 1;
    while (br < rows - 1) {
        int bc = 1;
        int r_end = br + block_h;
        if (r_end > rows - 1) {
            r_end = rows - 1;
        }

        while (bc < cols - 1) {
            int c_end = bc + block_w;
            if (c_end > cols - 1) {
                c_end = cols - 1;
            }

            r = br;
            while (r < r_end) {
                int c = bc;
                while (c < c_end) {
                    int sum =
                        src[r - 1][c - 1] + src[r - 1][c] + src[r - 1][c + 1] +
                        src[r][c - 1] + src[r][c] + src[r][c + 1] +
                        src[r + 1][c - 1] + src[r + 1][c] + src[r + 1][c + 1];

                    int lap = sum - src[r][c] * 9;
                    if (lap < 0) {
                        lap = -lap;
                    }
                    dst[r][c] = lap;
                    c++;
                }
                r++;
            }

            bc += block_w;
        }

        br += block_h;
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int blocked_neighborhood_score(int rows, int cols, const int src[rows][cols],
                               int dst[rows][cols])
{
    if (rows <= 0 || cols <= 0) {
        return -1;
    }

    for (int r = 0; r < rows; r++) {
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)&dst[r][c], vz, vl);
            c += (int)vl;
        }
    }

    if (rows < 3 || cols < 3) {
        return 0;
    }

    const int block_h = 8;
    const int block_w = 8;

    for (int br = 1; br < rows - 1; br += block_h) {
        int r_end = br + block_h;
        if (r_end > rows - 1) {
            r_end = rows - 1;
        }

        for (int bc = 1; bc < cols - 1; bc += block_w) {
            int c_end = bc + block_w;
            if (c_end > cols - 1) {
                c_end = cols - 1;
            }

            for (int r = br; r < r_end; r++) {
                const int32_t *rowm1 = (const int32_t *)&src[r - 1][0];
                const int32_t *row0 = (const int32_t *)&src[r][0];
                const int32_t *rowp1 = (const int32_t *)&src[r + 1][0];
                int32_t *drow = (int32_t *)&dst[r][0];

                int c = bc;
                while (c < c_end) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(c_end - c));

                    const int32_t *p00 = rowm1 + (c - 1);
                    const int32_t *p01 = rowm1 + c;
                    const int32_t *p02 = rowm1 + (c + 1);

                    const int32_t *p10 = row0 + (c - 1);
                    const int32_t *p11 = row0 + c;
                    const int32_t *p12 = row0 + (c + 1);

                    const int32_t *p20 = rowp1 + (c - 1);
                    const int32_t *p21 = rowp1 + c;
                    const int32_t *p22 = rowp1 + (c + 1);

                    vint32m1_t v00 = __riscv_vle32_v_i32m1(p00, vl);
                    vint32m1_t v01 = __riscv_vle32_v_i32m1(p01, vl);
                    vint32m1_t v02 = __riscv_vle32_v_i32m1(p02, vl);

                    vint32m1_t v10 = __riscv_vle32_v_i32m1(p10, vl);
                    vint32m1_t v11 = __riscv_vle32_v_i32m1(p11, vl);
                    vint32m1_t v12 = __riscv_vle32_v_i32m1(p12, vl);

                    vint32m1_t v20 = __riscv_vle32_v_i32m1(p20, vl);
                    vint32m1_t v21 = __riscv_vle32_v_i32m1(p21, vl);
                    vint32m1_t v22 = __riscv_vle32_v_i32m1(p22, vl);

                    vint32m1_t sum = __riscv_vadd_vv_i32m1(v00, v01, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, v02, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, v10, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, v11, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, v12, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, v20, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, v21, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, v22, vl);

                    vint32m1_t center_scaled = __riscv_vmul_vx_i32m1(v11, -9, vl);
                    vint32m1_t lap = __riscv_vadd_vv_i32m1(sum, center_scaled, vl);

                    vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(lap, 0, vl);
                    vint32m1_t lap_neg = __riscv_vneg_v_i32m1(lap, vl);
                    vint32m1_t lap_abs = __riscv_vmerge_vvm_i32m1(lap, lap_neg, mneg, vl);

                    __riscv_vse32_v_i32m1(drow + c, lap_abs, vl);
                    c += (int)vl;
                }
            }
        }
    }

    return 0;
}
