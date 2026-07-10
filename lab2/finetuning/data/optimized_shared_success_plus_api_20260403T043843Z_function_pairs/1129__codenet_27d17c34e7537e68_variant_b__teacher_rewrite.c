/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1129
 * Dataset record id: teacher::codenet_27d17c34e7537e68_variant_b::grounded_direct_v1
 * sample_id: codenet_27d17c34e7537e68_variant_b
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
int count_weighted_neighborhood_hits(const int *mat, int rows, int cols, int target)
{
    if (mat == 0 || rows < 3 || cols < 3) {
        return 0;
    }

    int hits = 0;
    for (int i = 1; i < rows - 1; ++i) {
        for (int j = 1; j < cols - 1; ++j) {
            int acc = 0;
            for (int di = -1; di <= 1; ++di) {
                for (int dj = -1; dj <= 1; ++dj) {
                    int weight = (di == 0 && dj == 0) ? 2 : 1;
                    acc += mat[(i + di) * cols + (j + dj)] * weight;
                }
            }
            if (acc + i + j == target) {
                ++hits;
            }
        }
    }

    return hits;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_weighted_neighborhood_hits(const int *mat, int rows, int cols, int target)
{
    if (mat == 0 || rows < 3 || cols < 3) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 1; i < rows - 1; ++i) {
        int j = 1;
        while (j < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - j));

            const int32_t *top = (const int32_t *)(mat + (i - 1) * cols + (j - 1));
            const int32_t *mid = (const int32_t *)(mat + i * cols + (j - 1));
            const int32_t *bot = (const int32_t *)(mat + (i + 1) * cols + (j - 1));

            vint32m1_t v_tl = __riscv_vle32_v_i32m1(top, vl);
            vint32m1_t v_tm = __riscv_vle32_v_i32m1(top + 1, vl);
            vint32m1_t v_tr = __riscv_vle32_v_i32m1(top + 2, vl);

            vint32m1_t v_ml = __riscv_vle32_v_i32m1(mid, vl);
            vint32m1_t v_mc = __riscv_vle32_v_i32m1(mid + 1, vl);
            vint32m1_t v_mr = __riscv_vle32_v_i32m1(mid + 2, vl);

            vint32m1_t v_bl = __riscv_vle32_v_i32m1(bot, vl);
            vint32m1_t v_bm = __riscv_vle32_v_i32m1(bot + 1, vl);
            vint32m1_t v_br = __riscv_vle32_v_i32m1(bot + 2, vl);

            vint32m1_t acc = __riscv_vadd_vv_i32m1(v_tl, v_tm, vl);
            acc = __riscv_vadd_vv_i32m1(acc, v_tr, vl);
            acc = __riscv_vadd_vv_i32m1(acc, v_ml, vl);
            acc = __riscv_vadd_vv_i32m1(acc, v_mr, vl);
            acc = __riscv_vadd_vv_i32m1(acc, v_bl, vl);
            acc = __riscv_vadd_vv_i32m1(acc, v_bm, vl);
            acc = __riscv_vadd_vv_i32m1(acc, v_br, vl);

            vint32m1_t v_mc2 = __riscv_vmul_vx_i32m1(v_mc, 2, vl);
            acc = __riscv_vadd_vv_i32m1(acc, v_mc2, vl);

            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vint32m1_t vcol = __riscv_vadd_vx_i32m1(__riscv_vreinterpret_v_u32m1_i32m1(vid), j, vl);
            vint32m1_t vsum = __riscv_vadd_vv_i32m1(acc, vcol, vl);
            vsum = __riscv_vadd_vx_i32m1(vsum, i, vl);

            vbool32_t mhit = __riscv_vmseq_vx_i32m1_b32(vsum, target, vl);
            vint32m1_t vinc = __riscv_vmv_v_x_i32m1(0, vl);
            vinc = __riscv_vadd_vx_i32m1_m(mhit, vinc, 1, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, vinc, vl);

            j += (int)vl;
        }
    }

    size_t vl = __riscv_vsetvl_e32m1(vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}
