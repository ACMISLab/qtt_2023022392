/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1737
 * Dataset record id: teacher::codenet_3e5d8eedbecffb4b_variant_a::grounded_direct_v1
 * sample_id: codenet_3e5d8eedbecffb4b_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int rebuild_active_scores(const int *scores, const unsigned char *is_active, int *active_scores, int rule_count, int stride, int penalty, long long *total_score) {
    long long sum = 0;
    int write = 0;

    for (int i = 0; i < rule_count; ++i) {
        int idx = i * stride;
        int adjusted = scores[idx] - penalty;
        if (is_active[i] != 0 && adjusted > 0) {
            active_scores[write] = adjusted;
            sum += adjusted;
            ++write;
        }
    }

    for (int i = write; i < rule_count; ++i) {
        active_scores[i] = 0;
    }

    if (total_score != 0) {
        *total_score = sum;
    }

    return write;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int rebuild_active_scores(const int *scores, const unsigned char *is_active, int *active_scores, int rule_count, int stride, int penalty, long long *total_score)
{
    if (rule_count <= 0) {
        if (total_score != 0) {
            *total_score = 0;
        }
        return 0;
    }

    int write = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    size_t vlmax = __riscv_vsetvl_e64m2((size_t)rule_count);
    vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vlmax);

    for (int i = 0; i < rule_count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(rule_count - i));
        const int *base = scores + (ptrdiff_t)i * (ptrdiff_t)stride;
        vint32m1_t v_scores = __riscv_vlse32_v_i32m1(base, byte_stride, vl);
        vint32m1_t v_adjusted = __riscv_vadd_vx_i32m1(v_scores, -penalty, vl);

        vuint8mf4_t v_active = __riscv_vle8_v_u8mf4(is_active + i, vl);
        vbool32_t m_active = __riscv_vmsne_vx_u8mf4_b32(v_active, 0, vl);
        vbool32_t m_pos = __riscv_vmsgt_vx_i32m1_b32(v_adjusted, 0, vl);
        vbool32_t m_sel = __riscv_vmand_mm_b32(m_active, m_pos, vl);
        size_t count = __riscv_vcpop_m_b32(m_sel, vl);

        vint32m1_t v_comp = __riscv_vcompress_vm_i32m1(v_adjusted, m_sel, vl);
        if (count > 0) {
            __riscv_vse32_v_i32m1((int32_t *)(active_scores + write), v_comp, count);
            vint64m2_t v_comp_w = __riscv_vwadd_vx_i64m2(v_comp, 0, count);
            vsum = __riscv_vadd_vv_i64m2(vsum, v_comp_w, count);
            write += (int)count;
        }

        i += (int)vl;
    }

    for (int i = write; i < rule_count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(rule_count - i));
        vint32m1_t v_zero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(active_scores + i), v_zero, vl);
        i += (int)vl;
    }

    if (total_score != 0) {
        vint64m1_t acc0 = __riscv_vmv_v_x_i64m1(0, vlmax);
        vint64m1_t vtotal = __riscv_vredsum_vs_i64m2_i64m1(vsum, acc0, vlmax);
        long long sum = 0;
        __riscv_vse64_v_i64m1((int64_t *)&sum, vtotal, (size_t)1);
        *total_score = sum;
    }

    return write;
}
