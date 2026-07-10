/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0958
 * Dataset record id: teacher::codenet_1ea5d85925822a2b_simple_seed::grounded_direct_v1
 * sample_id: codenet_1ea5d85925822a2b_simple_seed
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
int mark_reachable_simple(const char *M, int rows, int cols, int *vst, int vst_cnt) {
    int total = rows * cols;
    int res = 0;
    for (int i = 0; i < total; ++i) {
        if (M[i] == '.' && vst[i] != vst_cnt) {
            vst[i] = vst_cnt;
            ++res;
        }
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int mark_reachable_simple(const char *M, int rows, int cols, int *vst, int vst_cnt)
{
    int total = rows * cols;
    int res = 0;
    if (total <= 0) return 0;

    const uint8_t dot = (uint8_t)'.';
    const int32_t cnt = (int32_t)vst_cnt;
    int i = 0;
    while (i < total) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(total - i));

        vuint8m1_t vm = __riscv_vle8_v_u8m1((const uint8_t *)(M + i), vl);
        vbool8_t m_dot = __riscv_vmseq_vx_u8m1_b8(vm, dot, vl);

        vint32m4_t vcur = __riscv_vle32_v_i32m4((const int32_t *)(vst + i), vl);
        vbool8_t m_neq = __riscv_vmsne_vx_i32m4_b8(vcur, cnt, vl);

        vbool8_t m_upd = __riscv_vmand_mm_b8(m_dot, m_neq, vl);
        unsigned long upd = __riscv_vcpop_m_b8(m_upd, vl);
        if (upd) {
            vint32m4_t vcnt = __riscv_vmv_v_x_i32m4(cnt, vl);
            __riscv_vse32_v_i32m4_m(m_upd, (int32_t *)(vst + i), vcnt, vl);
            res += (int)upd;
        }

        i += (int)vl;
    }

    return res;
}
