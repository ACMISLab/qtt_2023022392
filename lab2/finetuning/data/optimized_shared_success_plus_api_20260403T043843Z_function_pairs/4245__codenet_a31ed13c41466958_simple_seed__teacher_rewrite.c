/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4245
 * Dataset record id: teacher::codenet_a31ed13c41466958_simple_seed::grounded_direct_v1
 * sample_id: codenet_a31ed13c41466958_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
int count_yuko_senbei(int tate, int yoko, const int ban[tate][yoko]) {
    int yuko_senbei = 0;
    for (int i = 0; i < yoko; i++) {
        int cont = 0;
        int cont2 = 0;
        for (int j = 0; j < tate; j++) {
            if (ban[j][i] == 1) {
                cont++;
            } else {
                cont2++;
            }
        }
        if (cont > (tate / 2)) {
            yuko_senbei += cont;
        }
    }
    return yuko_senbei;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_yuko_senbei(int tate, int yoko, const int ban[tate][yoko])
{
    int yuko_senbei = 0;
    const int half = tate / 2;

    for (int i = 0; i < yoko;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(yoko - i));
        const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vcount = vzero;

        for (int j = 0; j < tate; ++j) {
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)&ban[j][i], vl);
            vbool32_t m = __riscv_vmseq_vx_i32m1_b32(v, 1, vl);
            vcount = __riscv_vadd_vx_i32m1_m(m, vcount, 1, vl);
        }

        vbool32_t mmajor = __riscv_vmsgt_vx_i32m1_b32(vcount, half, vl);
        vint32m1_t vmajor_counts = __riscv_vmerge_vvm_i32m1(vzero, vcount, mmajor, vl);
        vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vmajor_counts, vzero, vl);
        yuko_senbei += __riscv_vmv_x_s_i32m1_i32(vsum);

        i += (int)vl;
    }

    return yuko_senbei;
}
