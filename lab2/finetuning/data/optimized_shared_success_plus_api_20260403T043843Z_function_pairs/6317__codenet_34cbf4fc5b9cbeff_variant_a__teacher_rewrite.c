/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6317
 * Dataset record id: teacher::codenet_34cbf4fc5b9cbeff_variant_a::skeleton_first_v1
 * sample_id: codenet_34cbf4fc5b9cbeff_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int prune_heap_and_reduce_stride(const int *d, int n, int stride,
                                 int *heap_pos, int *heap_key, int heap_size,
                                 int *mark)
{
    int total = 0;
    if (!d || !heap_pos || !heap_key || !mark || n <= 0 || heap_size <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    while (heap_size > 0) {
        while (heap_size > 0) {
            int top = heap_pos[0];
            if (top >= 0 && top < n && heap_key[0] <= d[top]) {
                break;
            }

            heap_size--;
            if (heap_size == 0) {
                break;
            }

            heap_pos[0] = heap_pos[heap_size];
            heap_key[0] = heap_key[heap_size];

            int p = 0;
            while (1) {
                int l = p * 2 + 1;
                int r = l + 1;
                if (l >= heap_size) {
                    break;
                }
                int c = l;
                if (r < heap_size && heap_key[r] < heap_key[l]) {
                    c = r;
                }
                if (heap_key[p] <= heap_key[c]) {
                    break;
                }

                int tk = heap_key[p];
                heap_key[p] = heap_key[c];
                heap_key[c] = tk;

                int ti = heap_pos[p];
                heap_pos[p] = heap_pos[c];
                heap_pos[c] = ti;

                p = c;
            }
        }

        if (heap_size == 0) {
            break;
        }

        int v = heap_pos[0];
        int base = d[v];
        total += base;

        int i = v % stride;
        while (i < n) {
            int diff = d[i] - base;
            if (diff > 0) {
                mark[i] += 1;
                total += diff;
            }
            i += stride;
        }

        heap_size--;
        if (heap_size == 0) {
            break;
        }

        heap_pos[0] = heap_pos[heap_size];
        heap_key[0] = heap_key[heap_size];

        int p = 0;
        while (1) {
            int l = p * 2 + 1;
            int r = l + 1;
            if (l >= heap_size) {
                break;
            }
            int c = l;
            if (r < heap_size && heap_key[r] < heap_key[l]) {
                c = r;
            }
            if (heap_key[p] <= heap_key[c]) {
                break;
            }

            int tk = heap_key[p];
            heap_key[p] = heap_key[c];
            heap_key[c] = tk;

            int ti = heap_pos[p];
            heap_pos[p] = heap_pos[c];
            heap_pos[c] = ti;

            p = c;
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int prune_heap_and_reduce_stride(const int *d, int n, int stride,
                                 int *heap_pos, int *heap_key, int heap_size,
                                 int *mark)
{
    int total = 0;
    if (!d || !heap_pos || !heap_key || !mark || n <= 0 || heap_size <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    while (heap_size > 0) {
        while (heap_size > 0) {
            int top = heap_pos[0];
            if (top >= 0 && top < n && heap_key[0] <= d[top]) {
                break;
            }

            heap_size--;
            if (heap_size == 0) {
                break;
            }

            heap_pos[0] = heap_pos[heap_size];
            heap_key[0] = heap_key[heap_size];

            int p = 0;
            while (1) {
                int l = p * 2 + 1;
                int r = l + 1;
                if (l >= heap_size) {
                    break;
                }
                int c = l;
                if (r < heap_size && heap_key[r] < heap_key[l]) {
                    c = r;
                }
                if (heap_key[p] <= heap_key[c]) {
                    break;
                }

                int tk = heap_key[p];
                heap_key[p] = heap_key[c];
                heap_key[c] = tk;

                int ti = heap_pos[p];
                heap_pos[p] = heap_pos[c];
                heap_pos[c] = ti;

                p = c;
            }
        }

        if (heap_size == 0) {
            break;
        }

        int v = heap_pos[0];
        int base = d[v];
        total += base;

        int start = v % stride;
        if (start < n) {
            int count = (n - start + stride - 1) / stride;

            uintptr_t d0 = (uintptr_t)(const void *)d;
            uintptr_t d1 = d0 + (uintptr_t)n * (uintptr_t)sizeof(int);
            uintptr_t m0 = (uintptr_t)(const void *)mark;
            uintptr_t m1 = m0 + (uintptr_t)n * (uintptr_t)sizeof(int);
            int overlap = (d0 < m1) && (m0 < d1);

            if (overlap) {
                for (int idx = start; idx < n; idx += stride) {
                    int diff = d[idx] - base;
                    if (diff > 0) {
                        mark[idx] += 1;
                        total += diff;
                    }
                }
            } else {
                ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);
                const int32_t *src = (const int32_t *)(const void *)d;
                int32_t *dst = (int32_t *)(void *)mark;

                size_t vl = __riscv_vsetvl_e32m1((size_t)count);

                vint32m1_t vtot = __riscv_vmv_v_x_i32m1(0, vl);
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);

                int off = 0;
                int limit = (count / (int)vl) * (int)vl;
                for (; off < limit; off += (int)vl) {
                    const int32_t *dp = src + (ptrdiff_t)start + (ptrdiff_t)off * (ptrdiff_t)stride;
                    int32_t *mp = dst + (ptrdiff_t)start + (ptrdiff_t)off * (ptrdiff_t)stride;

                    vint32m1_t vd = __riscv_vlse32_v_i32m1(dp, byte_stride, vl);
                    vint32m1_t diffv = __riscv_vsub_vx_i32m1(vd, (int32_t)base, vl);

                    vbool32_t mpos = __riscv_vmsgt_vx_i32m1_b32(diffv, 0, vl);
                    vint32m1_t vpos = __riscv_vmerge_vvm_i32m1(vzero, diffv, mpos, vl);
                    vtot = __riscv_vadd_vv_i32m1(vtot, vpos, vl);

                    vint32m1_t inc = __riscv_vmerge_vvm_i32m1(vzero, vone, mpos, vl);
                    vint32m1_t vm = __riscv_vlse32_v_i32m1(mp, byte_stride, vl);
                    vint32m1_t vm2 = __riscv_vadd_vv_i32m1(vm, inc, vl);
                    __riscv_vsse32_v_i32m1(mp, byte_stride, vm2, vl);
                }

                vint32m1_t vinit = __riscv_vmv_v_x_i32m1(0, vl);
                vint32m1_t vres = __riscv_vredsum_vs_i32m1_i32m1(vtot, vinit, vl);
                total += __riscv_vmv_x_s_i32m1_i32(vres);

                for (; off < count; ++off) {
                    int idx = start + off * stride;
                    int diff = d[idx] - base;
                    if (diff > 0) {
                        mark[idx] += 1;
                        total += diff;
                    }
                }
            }
        }

        heap_size--;
        if (heap_size == 0) {
            break;
        }

        heap_pos[0] = heap_pos[heap_size];
        heap_key[0] = heap_key[heap_size];

        int p = 0;
        while (1) {
            int l = p * 2 + 1;
            int r = l + 1;
            if (l >= heap_size) {
                break;
            }
            int c = l;
            if (r < heap_size && heap_key[r] < heap_key[l]) {
                c = r;
            }
            if (heap_key[p] <= heap_key[c]) {
                break;
            }

            int tk = heap_key[p];
            heap_key[p] = heap_key[c];
            heap_key[c] = tk;

            int ti = heap_pos[p];
            heap_pos[p] = heap_pos[c];
            heap_pos[c] = ti;

            p = c;
        }
    }

    return total;
}
