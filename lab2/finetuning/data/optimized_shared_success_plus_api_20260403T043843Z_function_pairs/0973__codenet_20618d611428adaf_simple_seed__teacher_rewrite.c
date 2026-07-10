/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0973
 * Dataset record id: teacher::codenet_20618d611428adaf_simple_seed::grounded_direct_v1
 * sample_id: codenet_20618d611428adaf_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
void floyd_relax_k_11(int *mpa, int k) {
    for (int idx = 0; idx < 121; ++idx) {
        int i = idx / 11;
        int j = idx % 11;
        int ij = i * 11 + j;
        int alt = mpa[i * 11 + k] + mpa[k * 11 + j];
        if (mpa[ij] > alt) {
            mpa[ij] = alt;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void floyd_relax_k_11(int *mpa, int k)
{
    int32_t *base = (int32_t *)mpa;
    int32_t *rowk = base + k * 11;

    for (int i = 0; i < 11; ++i) {
        int32_t *rowi = base + i * 11;
        int32_t aik = rowi[k];

        for (int j = 0; j < k; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(k - j));
            vint32m1_t vk = __riscv_vle32_v_i32m1((const int32_t *)(rowk + j), vl);
            vint32m1_t vcur = __riscv_vle32_v_i32m1((const int32_t *)(rowi + j), vl);
            vint32m1_t valt = __riscv_vadd_vx_i32m1(vk, aik, vl);
            vint32m1_t vout = __riscv_vmin_vv_i32m1(vcur, valt, vl);
            __riscv_vse32_v_i32m1(rowi + j, vout, vl);
            j += (int)vl;
        }

        {
            int32_t alt = rowi[k] + rowk[k];
            if (rowi[k] > alt) rowi[k] = alt;
        }

        aik = rowi[k];

        for (int j = k + 1; j < 11; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(11 - j));
            vint32m1_t vk = __riscv_vle32_v_i32m1((const int32_t *)(rowk + j), vl);
            vint32m1_t vcur = __riscv_vle32_v_i32m1((const int32_t *)(rowi + j), vl);
            vint32m1_t valt = __riscv_vadd_vx_i32m1(vk, aik, vl);
            vint32m1_t vout = __riscv_vmin_vv_i32m1(vcur, valt, vl);
            __riscv_vse32_v_i32m1(rowi + j, vout, vl);
            j += (int)vl;
        }
    }
}
