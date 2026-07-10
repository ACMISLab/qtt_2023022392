/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0959
 * Dataset record id: teacher::codenet_1eca7b0246cb3dd4_simple_seed::grounded_direct_v1
 * sample_id: codenet_1eca7b0246cb3dd4_simple_seed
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
int solve(const char *cars, int n) {
    int unique_like = 0;
    for (int i = 1; i < n; ++i) {
        int left_edge = (unsigned char)cars[i - 1];
        int right_edge = (unsigned char)cars[i];
        int first = (unsigned char)cars[0];
        int last = (unsigned char)cars[n - 1];
        unique_like += (left_edge != right_edge);
        unique_like += (first != right_edge);
        unique_like += (left_edge != last);
        unique_like += (first != last);
    }
    return unique_like;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int solve(const char *cars, int n)
{
    if (n <= 1) return 0;

    const unsigned char first = (unsigned char)cars[0];
    const unsigned char last = (unsigned char)cars[n - 1];

    int unique_like = (first != last) ? (n - 1) : 0;

    const unsigned char *pleft = (const unsigned char *)cars;
    const unsigned char *pright = pleft + 1;
    int remaining = n - 1;
    while (remaining > 0) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)remaining);

        vuint8m1_t vleft = __riscv_vle8_v_u8m1(pleft, vl);
        vuint8m1_t vright = __riscv_vle8_v_u8m1(pright, vl);

        vbool8_t m_lr = __riscv_vmsne_vv_u8m1_b8(vleft, vright, vl);
        vbool8_t m_fr = __riscv_vmsne_vx_u8m1_b8(vright, first, vl);
        vbool8_t m_ll = __riscv_vmsne_vx_u8m1_b8(vleft, last, vl);

        unique_like += (int)__riscv_vcpop_m_b8(m_lr, vl);
        unique_like += (int)__riscv_vcpop_m_b8(m_fr, vl);
        unique_like += (int)__riscv_vcpop_m_b8(m_ll, vl);

        pleft += vl;
        pright += vl;
        remaining -= (int)vl;
    }

    return unique_like;
}
