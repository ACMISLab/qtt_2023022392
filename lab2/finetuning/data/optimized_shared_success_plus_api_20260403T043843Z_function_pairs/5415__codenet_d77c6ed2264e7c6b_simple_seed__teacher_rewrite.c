/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5415
 * Dataset record id: teacher::codenet_d77c6ed2264e7c6b_simple_seed::grounded_direct_v1
 * sample_id: codenet_d77c6ed2264e7c6b_simple_seed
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
int bfs(char s, char g, const char *field, int *d, int h, int w) {
    int n = h * w;
    int i;

    for (i = 0; i < n; ++i) {
        d[i] = (field[i] == s) ? 0 : -1;
    }

    for (i = 0; i < n; ++i) {
        if (field[i] == g && d[i] == 0) {
            return 0;
        }
    }

    return -1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int bfs(char s, char g, const char *field, int *d, int h, int w)
{
    const int n = h * w;
    if (n <= 0) {
        return -1;
    }

    const int same = (s == g);
    const size_t nsz = (size_t)n;
    size_t i = 0;

    const size_t vlmax = __riscv_vsetvl_e8m1(nsz);
    vint32m4_t match_acc = __riscv_vmv_v_x_i32m4(0, vlmax);

    while (i < nsz) {
        const size_t vl = __riscv_vsetvl_e8m1(nsz - i);
        const vint8m1_t vfield = __riscv_vle8_v_i8m1((const int8_t *)field + i, vl);
        const vbool8_t m = __riscv_vmseq_vx_i8m1_b8(vfield, (int8_t)s, vl);

        vint32m4_t vout = __riscv_vmv_v_x_i32m4(-1, vl);
        vout = __riscv_vmerge_vxm_i32m4(vout, 0, m, vl);
        __riscv_vse32_v_i32m4((int32_t *)d + i, vout, vl);

        if (same) {
            vint32m4_t vone = __riscv_vmv_v_x_i32m4(0, vl);
            vone = __riscv_vmerge_vxm_i32m4(vone, 1, m, vl);
            match_acc = __riscv_vadd_vv_i32m4(match_acc, vone, vl);
        }

        i += vl;
    }

    if (!same) {
        return -1;
    }

    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, 1);
    const vint32m1_t vsum = __riscv_vredsum_vs_i32m4_i32m1(match_acc, vzero, vlmax);
    const int found = __riscv_vmv_x_s_i32m1_i32(vsum);
    return (found != 0) ? 0 : -1;
}
