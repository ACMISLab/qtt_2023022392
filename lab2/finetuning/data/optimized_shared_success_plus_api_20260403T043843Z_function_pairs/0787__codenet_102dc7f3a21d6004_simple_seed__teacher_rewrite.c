/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0787
 * Dataset record id: teacher::codenet_102dc7f3a21d6004_simple_seed::grounded_direct_v1
 * sample_id: codenet_102dc7f3a21d6004_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
int count_column_matches(const int *upsidedown, const int *osenbei, int size, int cols, int col) {
    int i;
    int res = 0;
    for (i = 0; i < size; ++i) {
        int cell = osenbei[i * cols + col];
        if ((upsidedown[i] && cell == 0) || (!upsidedown[i] && cell == 1)) {
            ++res;
        }
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_column_matches(const int *upsidedown, const int *osenbei, int size, int cols, int col)
{
    if (size <= 0) return 0;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)size);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vacc = vzero;

    for (int i = 0; i < size; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(size - i));

        const int32_t *up_ptr = (const int32_t *)(upsidedown + i);
        int idx0 = i * cols + col;
        const int32_t *cell_ptr = (const int32_t *)(osenbei + idx0);
        ptrdiff_t stride = (ptrdiff_t)cols * (ptrdiff_t)sizeof(int32_t);

        vint32m1_t vup = __riscv_vle32_v_i32m1(up_ptr, vl);
        vint32m1_t vcell = __riscv_vlse32_v_i32m1(cell_ptr, stride, vl);

        vbool32_t mup = __riscv_vmsne_vx_i32m1_b32(vup, 0, vl);
        vbool32_t mcell0 = __riscv_vmseq_vx_i32m1_b32(vcell, 0, vl);
        vbool32_t mcell1 = __riscv_vmseq_vx_i32m1_b32(vcell, 1, vl);

        vbool32_t mcase1 = __riscv_vmand_mm_b32(mup, mcell0, vl);
        vbool32_t mcase2 = __riscv_vmand_mm_b32(__riscv_vmnot_m_b32(mup, vl), mcell1, vl);
        vbool32_t mmatch = __riscv_vmor_mm_b32(mcase1, mcase2, vl);

        vint32m1_t vmatch = __riscv_vmerge_vxm_i32m1(vzero, 1, mmatch, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vmatch, vl);

        i += (int)vl;
    }

    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int32_t res = 0;
    __riscv_vse32_v_i32m1(&res, vred, 1);
    return (int)res;
}
