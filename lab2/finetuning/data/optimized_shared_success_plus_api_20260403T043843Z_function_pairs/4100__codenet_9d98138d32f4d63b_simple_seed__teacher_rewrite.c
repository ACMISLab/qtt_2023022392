/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4100
 * Dataset record id: teacher::codenet_9d98138d32f4d63b_simple_seed::grounded_direct_v1
 * sample_id: codenet_9d98138d32f4d63b_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
 * profile_bucket: vec1d_fp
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
double simple_seed_fp(int current, unsigned mask, int size, const int *dvds, const double *svs, const double *arr){
    int row = dvds[current];
    int base = row * size;
    double maxv = -arr[base];
    for(int i = 0; i < size; ++i){
        unsigned free_bit = (((mask >> i) & 1u) ^ 1u);
        int col = dvds[i];
        double cand = svs[i] - arr[base + col];
        double pick = free_bit ? cand : maxv;
        maxv = pick > maxv ? pick : maxv;
    }
    return maxv;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double simple_seed_fp(int current, unsigned mask, int size, const int *dvds, const double *svs, const double *arr)
{
    int row = dvds[current];
    int base = row * size;
    const double *row_arr = arr + base;

    double maxv = -row_arr[0];
    if (size <= 0 || maxv != maxv) return maxv;

    const double neg_inf = -__builtin_inf();

    size_t vlmax = __riscv_vsetvl_e64m1((size_t)size);
    vfloat64m1_t v_max = __riscv_vfmv_v_f_f64m1(maxv, vlmax);

    for (int i = 0; i < size;) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(size - i));

        vfloat64m1_t v_svs = __riscv_vle64_v_f64m1(svs + i, vl);

        vuint32mf2_t vcol = __riscv_vle32_v_u32mf2((const uint32_t *)(dvds + i), vl);
        vuint32mf2_t voffs = __riscv_vsll_vx_u32mf2(vcol, 3, vl);
        vfloat64m1_t v_arr = __riscv_vluxei32_v_f64m1(row_arr, voffs, vl);

        vfloat64m1_t v_cand = __riscv_vfsub_vv_f64m1(v_svs, v_arr, vl);

        vuint32mf2_t vid = __riscv_vid_v_u32mf2(vl);
        vuint32mf2_t vpos = __riscv_vadd_vx_u32mf2(vid, (uint32_t)i, vl);
        vuint32mf2_t vmask = __riscv_vmv_v_x_u32mf2((uint32_t)mask, vl);
        vuint32mf2_t vshift = __riscv_vsrl_vv_u32mf2(vmask, vpos, vl);
        vuint32mf2_t vbit = __riscv_vand_vx_u32mf2(vshift, 1u, vl);
        vbool64_t free_m = __riscv_vmseq_vx_u32mf2_b64(vbit, 0u, vl);

        vfloat64m1_t vneg = __riscv_vfmv_v_f_f64m1(neg_inf, vl);
        vfloat64m1_t v_cand_masked = __riscv_vmerge_vvm_f64m1(vneg, v_cand, free_m, vl);
        v_max = __riscv_vfmax_vv_f64m1(v_max, v_cand_masked, vl);

        i += (int)vl;
    }

    double out_buf[vlmax];
    __riscv_vse64_v_f64m1(out_buf, v_max, vlmax);
    for (size_t k = 0; k < vlmax; ++k) {
        if (out_buf[k] > maxv) maxv = out_buf[k];
    }

    return maxv;
}
