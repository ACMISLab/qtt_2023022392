/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1832
 * Dataset record id: teacher::codenet_41f5265cf0a3c81d_simple_seed::grounded_direct_v1
 * sample_id: codenet_41f5265cf0a3c81d_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int update_best_score_if_equal(int D, int H, int W, const int *logg, const int *fie, int ans) {
    if (D != H) {
        return ans;
    }
    int total = 0;
    for (int i = 0; i < W; ++i) {
        int same = 0;
        for (int j = 0; j < H; ++j) {
            if (logg[j] == *(fie + j * W + i)) {
                ++same;
            }
        }
        int diff = H - same;
        total += (same >= diff) ? same : diff;
    }
    return (total > ans) ? total : ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int update_best_score_if_equal(int D, int H, int W, const int *logg, const int *fie, int ans)
{
    if (D != H) {
        return ans;
    }

    if (W <= 0) {
        return (0 > ans) ? 0 : ans;
    }

    size_t vl = __riscv_vsetvlmax_e32m1();
    vuint32m1_t vid = __riscv_vid_v_u32m1(vl);

    vint32m1_t vtotal = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vH = __riscv_vmv_v_x_i32m1(H, vl);

    for (size_t col = 0; col < (size_t)W; col += vl) {
        size_t rem = (size_t)W - col;
        vbool32_t mvalid = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)rem, vl);

        vint32m1_t vsame = __riscv_vmv_v_x_i32m1(0, vl);

        for (int j = 0; j < H; ++j) {
            int32_t target = (int32_t)logg[j];
            const int32_t *row = (const int32_t *)(fie + (size_t)j * (size_t)W + col);
            vint32m1_t vf = __riscv_vle32_v_i32m1_m(mvalid, row, vl);
            vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vf, target, vl);
            vsame = __riscv_vadd_vx_i32m1_m(meq, vsame, 1, vl);
        }

        vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vH, vsame, vl);
        vint32m1_t vmax = __riscv_vmax_vv_i32m1(vsame, vdiff, vl);
        vtotal = __riscv_vadd_vv_i32m1_m(mvalid, vtotal, vmax, vl);
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vtotal, vzero, vl);
    int32_t out[1];
    __riscv_vse32_v_i32m1(out, vred, 1);

    int total = (int)out[0];
    return (total > ans) ? total : ans;
}
