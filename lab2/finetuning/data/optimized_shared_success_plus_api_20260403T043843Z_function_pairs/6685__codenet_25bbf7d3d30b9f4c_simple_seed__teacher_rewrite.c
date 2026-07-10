/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6685
 * Dataset record id: teacher::codenet_25bbf7d3d30b9f4c_simple_seed::grounded_direct_v1
 * sample_id: codenet_25bbf7d3d30b9f4c_simple_seed
 * split: val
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
int count_simple(const int *flag, const int *J, int h, int w) {
    int res = 0;
    for (int j = 0; j < w; ++j) {
        int tmp = 0;
        for (int i = 0; i < h; ++i) {
            if ((flag[i] && !J[i * w + j]) || (!flag[i] && J[i * w + j])) {
                ++tmp;
            }
        }
        res += (tmp < h - tmp) ? (h - tmp) : tmp;
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_simple(const int *flag, const int *J, int h, int w)
{
    int res = 0;

    for (int j = 0; j < w; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(w - j));
        vint32m1_t tmpv = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t zeros = __riscv_vmv_v_x_i32m1(0, vl);

        for (int i = 0; i < h; ++i) {
            const int32_t *row = (const int32_t *)(J + (size_t)i * (size_t)w + (size_t)j);
            vint32m1_t jv = __riscv_vle32_v_i32m1(row, vl);

            vbool32_t m = flag[i]
                ? __riscv_vmseq_vx_i32m1_b32(jv, 0, vl)
                : __riscv_vmsne_vx_i32m1_b32(jv, 0, vl);

            vint32m1_t inc = __riscv_vmerge_vxm_i32m1(zeros, 1, m, vl);
            tmpv = __riscv_vadd_vv_i32m1(tmpv, inc, vl);
        }

        vint32m1_t otherv = __riscv_vrsub_vx_i32m1(tmpv, h, vl);
        vint32m1_t maxv = __riscv_vmax_vv_i32m1(tmpv, otherv, vl);
        vint32m1_t red0 = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t sumv = __riscv_vredsum_vs_i32m1_i32m1(maxv, red0, vl);
        res += __riscv_vmv_x_s_i32m1_i32(sumv);

        j += (int)vl;
    }

    return res;
}
