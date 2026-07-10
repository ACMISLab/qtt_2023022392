/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1015
 * Dataset record id: teacher::codenet_23ae212f19686095_variant_a::grounded_direct_v1
 * sample_id: codenet_23ae212f19686095_variant_a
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
int topo_minheap_strided_reduce(
    int n,
    const int *row_ptr,
    const int *col_idx,
    int *in_deg,
    const int *signal,
    int signal_stride,
    int *order,
    long long *prefix_sum,
    int *heap_buf
) {
    if (n < 0 || signal_stride <= 0) return 0;
    if (n == 0) return 1;
    if (row_ptr == 0 || col_idx == 0 || in_deg == 0 || signal == 0 ||
        order == 0 || prefix_sum == 0 || heap_buf == 0) {
        return 0;
    }

    int heap_size = 0;
    int i = 0;
    while (i < n) {
        if (in_deg[i] == 0) {
            int p = heap_size;
            heap_buf[heap_size++] = i;
            while (p > 0) {
                int parent = (p - 1) >> 1;
                if (heap_buf[parent] <= heap_buf[p]) break;
                int t = heap_buf[parent];
                heap_buf[parent] = heap_buf[p];
                heap_buf[p] = t;
                p = parent;
            }
        }
        i++;
    }

    long long acc = 0;
    int produced = 0;

    while (heap_size > 0) {
        int v = heap_buf[0];
        heap_size--;

        if (heap_size > 0) {
            heap_buf[0] = heap_buf[heap_size];
            int p = 0;
            while (1) {
                int left = p * 2 + 1;
                if (left >= heap_size) break;
                int right = left + 1;
                int child = left;
                if (right < heap_size && heap_buf[right] < heap_buf[left]) child = right;
                if (heap_buf[p] <= heap_buf[child]) break;
                int t = heap_buf[p];
                heap_buf[p] = heap_buf[child];
                heap_buf[child] = t;
                p = child;
            }
        }

        order[produced] = v;
        acc += (long long)signal[v * signal_stride];
        prefix_sum[produced] = acc;
        produced++;

        int e = row_ptr[v];
        int e_end = row_ptr[v + 1];
        while (e < e_end) {
            int to = col_idx[e];
            int d = in_deg[to] - 1;
            in_deg[to] = d;
            if (d == 0) {
                int p = heap_size;
                heap_buf[heap_size++] = to;
                while (p > 0) {
                    int parent = (p - 1) >> 1;
                    if (heap_buf[parent] <= heap_buf[p]) break;
                    int t = heap_buf[parent];
                    heap_buf[parent] = heap_buf[p];
                    heap_buf[p] = t;
                    p = parent;
                }
            }
            e++;
        }
    }

    return produced == n;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int topo_minheap_strided_reduce(int n, const int *row_ptr, const int *col_idx, int *in_deg, const int *signal, int signal_stride, int *order, long long *prefix_sum, int *heap_buf)
{
    if (n < 0 || signal_stride <= 0) return 0;
    if (n == 0) return 1;
    if (row_ptr == 0 || col_idx == 0 || in_deg == 0 || signal == 0 ||
        order == 0 || prefix_sum == 0 || heap_buf == 0) {
        return 0;
    }

    int heap_size = 0;
    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(n - i));
        vint32m8_t vdeg = __riscv_vle32_v_i32m8((const int32_t *)(in_deg + i), vl);
        vbool4_t m = __riscv_vmseq_vx_i32m8_b4(vdeg, 0, vl);

        size_t cnt = __riscv_vcpop_m_b4(m, vl);
        if (cnt) {
            vuint32m8_t vidx = __riscv_vid_v_u32m8(vl);
            vidx = __riscv_vadd_vx_u32m8(vidx, (uint32_t)i, vl);

            vuint32m8_t packed = __riscv_vcompress_vm_u32m8(vidx, m, vl);
            __riscv_vse32_v_u32m8((uint32_t *)(heap_buf + heap_size), packed, cnt);
            heap_size += (int)cnt;
        }

        i += (int)vl;
    }

    int64_t acc = 0;
    int produced = 0;

    while (heap_size > 0) {
        int v = heap_buf[0];
        heap_size--;

        if (heap_size > 0) {
            heap_buf[0] = heap_buf[heap_size];
            int p = 0;
            while (1) {
                int left = p * 2 + 1;
                if (left >= heap_size) break;
                int right = left + 1;
                int child = left;
                if (right < heap_size && heap_buf[right] < heap_buf[left]) child = right;
                if (heap_buf[p] <= heap_buf[child]) break;
                int t = heap_buf[p];
                heap_buf[p] = heap_buf[child];
                heap_buf[child] = t;
                p = child;
            }
        }

        order[produced] = v;
        acc += (int64_t)signal[v * signal_stride];

        prefix_sum[produced] = (long long)acc;
        produced++;

        int e = row_ptr[v];
        int e_end = row_ptr[v + 1];
        while (e < e_end) {
            int to = col_idx[e];
            int d = in_deg[to] - 1;
            in_deg[to] = d;
            if (d == 0) {
                int p = heap_size;
                heap_buf[heap_size++] = to;
                while (p > 0) {
                    int parent = (p - 1) >> 1;
                    if (heap_buf[parent] <= heap_buf[p]) break;
                    int t = heap_buf[parent];
                    heap_buf[parent] = heap_buf[p];
                    heap_buf[p] = t;
                    p = parent;
                }
            }
            e++;
        }
    }

    return produced == n;
}
