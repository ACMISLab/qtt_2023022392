/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1062
 * Dataset record id: teacher::codenet_2595cbc456cb6539_variant_a::grounded_direct_v1
 * sample_id: codenet_2595cbc456cb6539_variant_a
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
int csr_level_reduce_stride(const int *row_ptr, const int *col_idx, int nV, int src, int stride, int *visited, int *queue) {
    int i;
    int head = 0;
    int tail = 0;
    int reduced = 0;

    if (nV <= 0 || src < 0 || src >= nV) return 0;
    if (stride <= 0) stride = 1;

    for (i = 0; i < nV; ++i) {
        visited[i] = -1;
    }

    visited[src] = 0;
    queue[tail++] = src;

    while (head < tail) {
        int u = queue[head++];
        int begin = row_ptr[u];
        int end = row_ptr[u + 1];

        for (i = begin; i < end; ++i) {
            int v = col_idx[i];
            if (v >= 0 && v < nV && visited[v] == -1) {
                visited[v] = visited[u] + 1;
                queue[tail++] = v;
            }
        }
    }

    for (i = 0; i < nV; i += stride) {
        if (visited[i] >= 0) {
            reduced += visited[i] + 1;
        }
    }

    return reduced;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int csr_level_reduce_stride(const int *row_ptr, const int *col_idx, int nV, int src, int stride, int *visited, int *queue) {
    int head = 0;
    int tail = 0;
    int reduced = 0;

    if (nV <= 0 || src < 0 || src >= nV) return 0;
    if (stride <= 0) stride = 1;

    for (int i = 0; i < nV; ) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(nV - i));
        vint32m8_t vneg1 = __riscv_vmv_v_x_i32m8(-1, vl);
        __riscv_vse32_v_i32m8(visited + i, vneg1, vl);
        i += (int)vl;
    }

    visited[src] = 0;
    queue[tail++] = src;

    while (head < tail) {
        int u = queue[head++];
        int begin = row_ptr[u];
        int end = row_ptr[u + 1];

        for (int i = begin; i < end; ++i) {
            int v = col_idx[i];
            if (v >= 0 && v < nV && visited[v] == -1) {
                visited[v] = visited[u] + 1;
                queue[tail++] = v;
            }
        }
    }

    int count = (nV + stride - 1) / stride;
    if (count <= 0) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int p = 0; p < count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - p));
        const int *base = visited + (long)p * (long)stride;

        vint32m1_t vvis = (stride == 1) ? __riscv_vle32_v_i32m1(base, vl)
                                        : __riscv_vlse32_v_i32m1(base, byte_stride, vl);

        vbool32_t m_ge0 = __riscv_vmsge_vx_i32m1_b32(vvis, 0, vl);
        vint32m1_t vplus = __riscv_vadd_vx_i32m1(vvis, 1, vl);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vsel = __riscv_vmerge_vvm_i32m1(vzero, vplus, m_ge0, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vsel, vl);

        p += (int)vl;
    }

    vint32m1_t init = __riscv_vmv_v_x_i32m1(0, 1);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, init, vlmax);
    __riscv_vse32_v_i32m1(&reduced, vsum, 1);

    return reduced;
}
