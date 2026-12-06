#include <iostream>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <climits>
#include <charconv>
#include <vector>
#include <string>
#include <thread>
#include <chrono>
#include <iomanip>
#include <sstream>
#include <ctime>
#include <algorithm>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>
#include <utility>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

using namespace std;

struct Range {
    size_t left;
    size_t right; // 不包含 right，區間為 [left, right)
};

// 1-pass 無分支 carry-in-register Bubble Sort（用於收尾小區間）
static inline void bubbleSortTail(int* __restrict arr, size_t end) {
    while (end > 0) {
        int cur = arr[0];
        int swapped = 0;
        for (size_t j = 0; j < end; ++j) {
            int nxt = arr[j + 1];
            int lo = cur < nxt ? cur : nxt;
            int hi = cur < nxt ? nxt : cur;
            swapped |= (cur > nxt);
            arr[j] = lo;
            cur = hi;
        }
        arr[end] = cur;
        if (!swapped) break;
        --end;
    }
}

#if defined(__ARM_NEON) || defined(__aarch64__)
// ARM NEON Systolic Multi-Pass Bubble Sort：
// 利用 M 條 4-lane NEON 向量同時管線化推進 4*M 輪相鄰比較交換（純粹 Bubble Sort 語意），
// 並於最後一組向量偵測是否完全無交換以提早結束。
template <int M>
static inline bool bubbleSortNeonPass(int* __restrict arr, size_t end) {
    constexpr int K = 4 * M;
    const int32x4_t vmin_init = vdupq_n_s32(INT32_MIN);
    int32x4_t C[M];
    int32x4_t L[M];
    #pragma unroll
    for (int m = 0; m < M; ++m) {
        C[m] = vmin_init;
        L[m] = vmin_init;
    }
    uint32x4_t any_swap = vdupq_n_u32(0);

    auto step = [&](int32x4_t in_lane3) -> int32x4_t {
        int32x4_t prev_lo = in_lane3;
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            int32x4_t v = vextq_s32(prev_lo, L[m], 3);
            prev_lo = L[m];
            int32x4_t lo = vminq_s32(C[m], v);
            int32x4_t hi = vmaxq_s32(C[m], v);
            if (m == M - 1) {
                any_swap = vorrq_u32(any_swap, vcgtq_s32(C[m], v));
            }
            C[m] = hi;
            L[m] = lo;
        }
        return L[M - 1];
    };

    // Prologue：填滿 2*K - 1 步管線延遲
    for (size_t t = 0; t < static_cast<size_t>(2 * K - 1); ++t) {
        step(vdupq_n_s32(arr[t]));
    }

    // Main steady-state：每次向量載入 4 筆元素，推進 4 步
    size_t out_idx = 0;
    size_t t = static_cast<size_t>(2 * K - 1);
    for (; t + 3 <= end; t += 4) {
        int32x4_t in4 = vld1q_s32(arr + t);
        int32x4_t o0 = step(vextq_s32(in4, in4, 1));
        int32x4_t o1 = step(vextq_s32(in4, in4, 2));
        int32x4_t o2 = step(vextq_s32(in4, in4, 3));
        int32x4_t o3 = step(in4);
        arr[out_idx]     = vgetq_lane_s32(o0, 3);
        arr[out_idx + 1] = vgetq_lane_s32(o1, 3);
        arr[out_idx + 2] = vgetq_lane_s32(o2, 3);
        arr[out_idx + 3] = vgetq_lane_s32(o3, 3);
        out_idx += 4;
    }
    for (; t <= end; ++t) {
        int32x4_t o = step(vdupq_n_s32(arr[t]));
        arr[out_idx++] = vgetq_lane_s32(o, 3);
    }

    // Epilogue：送入 2*K - 1 個 INT32_MAX 將管線內最大 K 個元素依序沖出
    const int32x4_t vmax_v = vdupq_n_s32(INT32_MAX);
    for (int e = 0; e < 2 * K - 1; ++e) {
        int32x4_t o = step(vmax_v);
        arr[out_idx++] = vgetq_lane_s32(o, 3);
    }

    return vgetq_lane_u32(any_swap, 3) != 0;
}

// 1. Bubble Sort（ARM NEON 多輪融合管線 + 提早結束優化）
void bubbleSort(int* arr, size_t left, size_t right) {
    if (right <= left + 1) return;
    int* __restrict p = arr + left;
    size_t end = right - left - 1;

    while (end >= 96) {
        if (!bubbleSortNeonPass<12>(p, end)) return;
        end -= 48;
    }
    while (end >= 32) {
        if (!bubbleSortNeonPass<4>(p, end)) return;
        end -= 16;
    }
    while (end >= 8) {
        if (!bubbleSortNeonPass<1>(p, end)) return;
        end -= 4;
    }
    bubbleSortTail(p, end);
}
#else
// 跨平台備援：多輪融合無分支 Bubble Sort + 提早結束優化
template <int K>
static inline void bubbleSortFused(int* __restrict arr, size_t& end) {
    while (end >= static_cast<size_t>(K)) {
        int c[K];
        c[0] = arr[0];
        int swapped = 0;
        for (int p = 1; p < K; ++p) {
            int v = arr[p];
            for (int r = 0; r < p; ++r) {
                int a = c[r];
                int lo = a < v ? a : v;
                int hi = a < v ? v : a;
                swapped |= (a > v);
                c[r] = hi;
                v = lo;
            }
            c[p] = v;
        }
        for (size_t j = static_cast<size_t>(K); j <= end; ++j) {
            int v = arr[j];
            {
                int a = c[0];
                int lo = a < v ? a : v;
                int hi = a < v ? v : a;
                swapped |= (a > v);
                c[0] = hi;
                v = lo;
            }
            for (int r = 1; r < K; ++r) {
                int a = c[r];
                int lo = a < v ? a : v;
                int hi = a < v ? v : a;
                c[r] = hi;
                v = lo;
            }
            arr[j - K] = v;
        }
        for (int r = 0; r < K; ++r) {
            arr[end - static_cast<size_t>(r)] = c[r];
        }
        if (!swapped) {
            end = 0;
            return;
        }
        end -= static_cast<size_t>(K);
    }
}

void bubbleSort(int* arr, size_t left, size_t right) {
    if (right <= left + 1) return;
    int* __restrict p = arr + left;
    size_t end = right - left - 1;
    bubbleSortFused<12>(p, end);
    bubbleSortTail(p, end);
}
#endif

// 2. Merge 兩個相鄰區間 [left, mid) 與 [mid, right)，直接寫入 dst[left, right)（免回拷）
void mergeRanges(const int* __restrict src, int* __restrict dst, size_t left, size_t mid, size_t right) {
    // 若左右兩段已經有序，直接整塊複製
    if (left < mid && mid < right && src[mid - 1] <= src[mid]) {
        memcpy(dst + left, src + left, (right - left) * sizeof(int));
        return;
    }

    const int* __restrict p1 = src + left;
    const int* __restrict e1 = src + mid;
    const int* __restrict p2 = src + mid;
    const int* __restrict e2 = src + right;
    int* __restrict out = dst + left;

    while (p1 < e1 && p2 < e2) {
        if (*p1 <= *p2) {
            *out++ = *p1++;
        } else {
            *out++ = *p2++;
        }
    }
    if (p1 < e1) {
        memcpy(out, p1, static_cast<size_t>(e1 - p1) * sizeof(int));
    } else if (p2 < e2) {
        memcpy(out, p2, static_cast<size_t>(e2 - p2) * sizeof(int));
    }
}

// 切分資料成 K 份
vector<Range> splitRanges(size_t n, int k) {
    size_t uk = static_cast<size_t>(k);
    vector<Range> ranges;
    ranges.reserve(uk);
    size_t base = n / uk;
    size_t rem = n % uk;
    size_t cur = 0;
    for (size_t i = 0; i < uk; ++i) {
        size_t len = base + (i < rem ? 1 : 0);
        ranges.push_back({cur, cur + len});
        cur += len;
    }
    return ranges;
}

// 方法 1：單一 Process 直接 BubbleSort
void method1(vector<int>& data) {
    bubbleSort(data.data(), 0, data.size());
}

// 方法 2：單一 Process 切 K 份 BubbleSort + 二元樹 MergeSort (K-1 次合併，Ping-Pong 雙緩衝)
void method2(vector<int>& data, int k) {
    size_t n = data.size();
    vector<int> temp(n);
    vector<Range> ranges = splitRanges(n, k);

    for (const auto& r : ranges) {
        bubbleSort(data.data(), r.left, r.right);
    }

    int* src = data.data();
    int* dst = temp.data();

    while (ranges.size() > 1) {
        vector<Range> nextRanges;
        nextRanges.reserve((ranges.size() + 1) / 2);
        for (size_t i = 0; i < ranges.size(); i += 2) {
            if (i + 1 < ranges.size()) {
                mergeRanges(src, dst, ranges[i].left, ranges[i].right, ranges[i + 1].right);
                nextRanges.push_back({ranges[i].left, ranges[i + 1].right});
            } else {
                memcpy(dst + ranges[i].left, src + ranges[i].left,
                       (ranges[i].right - ranges[i].left) * sizeof(int));
                nextRanges.push_back(ranges[i]);
            }
        }
        swap(src, dst);
        ranges = std::move(nextRanges);
    }

    if (src == temp.data()) {
        data.swap(temp);
    }
}

// 方法 3：K 個 Processes 做 BubbleSort + (K-1) 個 Processes 做 MergeSort
void method3(vector<int>& data, int k) {
    size_t n = data.size();
    size_t bytes = n * sizeof(int);
    size_t totalBytes = bytes * 2;

    // 單次 mmap 配置雙緩衝匿名共享記憶體（Ping-Pong 免回拷）
    int* sharedBuf = static_cast<int*>(
        mmap(nullptr, totalBytes, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0)
    );
    if (sharedBuf == MAP_FAILED) {
        cerr << "mmap failed!" << endl;
        exit(1);
    }

    int* src = sharedBuf;
    int* dst = sharedBuf + n;
    memcpy(src, data.data(), bytes);

    vector<Range> ranges = splitRanges(n, k);
    fflush(nullptr);

    // 階段 1：Fork K 個 processes 各自做 BubbleSort
    vector<pid_t> pids;
    pids.reserve(ranges.size());
    for (const auto& r : ranges) {
        pid_t pid = fork();
        if (pid == 0) {
            bubbleSort(src, r.left, r.right);
            _exit(0);
        } else if (pid > 0) {
            pids.push_back(pid);
        } else {
            cerr << "fork failed!" << endl;
            exit(1);
        }
    }
    for (pid_t pid : pids) {
        waitpid(pid, nullptr, 0);
    }

    // 階段 2：逐層 Fork 總共 (K-1) 個 processes 做 MergeSort
    while (ranges.size() > 1) {
        vector<Range> nextRanges;
        vector<pid_t> mergePids;
        nextRanges.reserve((ranges.size() + 1) / 2);
        mergePids.reserve(ranges.size() / 2);

        for (size_t i = 0; i < ranges.size(); i += 2) {
            if (i + 1 < ranges.size()) {
                size_t l = ranges[i].left;
                size_t m = ranges[i].right;
                size_t r = ranges[i + 1].right;

                pid_t pid = fork();
                if (pid == 0) {
                    mergeRanges(src, dst, l, m, r);
                    _exit(0);
                } else if (pid > 0) {
                    mergePids.push_back(pid);
                } else {
                    cerr << "fork failed!" << endl;
                    exit(1);
                }
                nextRanges.push_back({l, r});
            } else {
                // 輪空區間由父行程在子行程並行合併時順便搬移至 dst
                memcpy(dst + ranges[i].left, src + ranges[i].left,
                       (ranges[i].right - ranges[i].left) * sizeof(int));
                nextRanges.push_back(ranges[i]);
            }
        }
        for (pid_t pid : mergePids) {
            waitpid(pid, nullptr, 0);
        }
        swap(src, dst);
        ranges = std::move(nextRanges);
    }

    // 將最終排序結果複製回主記憶體並釋放共享記憶體
    memcpy(data.data(), src, bytes);
    munmap(sharedBuf, totalBytes);
}

// 方法 4：K 個 Threads 做 BubbleSort + (K-1) 個 Threads 做 MergeSort
void method4(vector<int>& data, int k) {
    size_t n = data.size();
    vector<int> temp(n);
    vector<Range> ranges = splitRanges(n, k);

    // 階段 1：建立 K 個 threads 各自做 BubbleSort
    vector<thread> sortThreads;
    sortThreads.reserve(ranges.size());
    for (const auto& r : ranges) {
        sortThreads.emplace_back(bubbleSort, data.data(), r.left, r.right);
    }
    for (auto& t : sortThreads) {
        t.join();
    }

    int* src = data.data();
    int* dst = temp.data();

    // 階段 2：逐層建立總共 (K-1) 個 threads 做 MergeSort
    while (ranges.size() > 1) {
        vector<Range> nextRanges;
        vector<thread> mergeThreads;
        nextRanges.reserve((ranges.size() + 1) / 2);
        mergeThreads.reserve(ranges.size() / 2);

        for (size_t i = 0; i < ranges.size(); i += 2) {
            if (i + 1 < ranges.size()) {
                size_t l = ranges[i].left;
                size_t m = ranges[i].right;
                size_t r = ranges[i + 1].right;
                mergeThreads.emplace_back(mergeRanges, src, dst, l, m, r);
                nextRanges.push_back({l, r});
            } else {
                memcpy(dst + ranges[i].left, src + ranges[i].left,
                       (ranges[i].right - ranges[i].left) * sizeof(int));
                nextRanges.push_back(ranges[i]);
            }
        }
        for (auto& t : mergeThreads) {
            t.join();
        }
        swap(src, dst);
        ranges = std::move(nextRanges);
    }

    if (src == temp.data()) {
        data.swap(temp);
    }
}

// 高速讀取整數檔案
bool readInputFast(const string& inputPath, vector<int>& data) {
    FILE* fp = fopen(inputPath.c_str(), "rb");
    if (!fp) return false;

    if (fseek(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        return false;
    }
    long fsize = ftell(fp);
    if (fsize < 0) {
        fclose(fp);
        return false;
    }
    rewind(fp);

    if (fsize == 0) {
        fclose(fp);
        return true;
    }

    size_t sz = static_cast<size_t>(fsize);
    string buf(sz, '\0');
    size_t nread = fread(buf.data(), 1, sz, fp);
    fclose(fp);

    data.reserve(nread / 5 + 16);
    const char* p = buf.data();
    const char* end = p + nread;

    while (p < end) {
        while (p < end && static_cast<unsigned char>(*p) <= ' ') ++p;
        if (p >= end) break;

        bool neg = false;
        if (*p == '-') {
            neg = true;
            ++p;
        } else if (*p == '+') {
            ++p;
        }

        if (p >= end || *p < '0' || *p > '9') break;

        uint32_t acc = 0;
        while (p < end && *p >= '0' && *p <= '9') {
            acc = acc * 10u + static_cast<uint32_t>(*p - '0');
            ++p;
        }
        int val = neg ? static_cast<int>(0u - acc) : static_cast<int>(acc);
        data.push_back(val);
    }
    return true;
}

// 取得符合格式的 UTC+8 時間字串：YYYY-MM-DD HH:MM:SS.ffffff+08:00
string getFormattedTimeUTC8() {
    using namespace std::chrono;
    auto now = system_clock::now();
    auto us = duration_cast<microseconds>(now.time_since_epoch()) % 1000000;
    time_t tt = system_clock::to_time_t(now);
    tt += 8 * 3600; // 強制轉為 UTC+8，避免受系統時區影響

    tm utc8_tm{};
    gmtime_r(&tt, &utc8_tm);

    ostringstream oss;
    oss << put_time(&utc8_tm, "%Y-%m-%d %H:%M:%S")
        << "." << setfill('0') << setw(6) << us.count()
        << "+08:00";
    return oss.str();
}

// 高速批次緩衝寫檔
bool writeOutputFast(const string& outputPath, const vector<int>& data, double elapsedSec) {
    FILE* fp = fopen(outputPath.c_str(), "wb");
    if (!fp) return false;

    constexpr size_t BUF_SIZE = 1 << 20; // 1 MB 緩衝區
    string outBuf;
    outBuf.resize(BUF_SIZE);
    char* base = outBuf.data();
    char* cur = base;
    char* limit = base + BUF_SIZE - 64;

    auto flushBuf = [&]() {
        if (cur > base) {
            fwrite(base, 1, static_cast<size_t>(cur - base), fp);
            cur = base;
        }
    };

    const char header[] = "Sort : \n";
    memcpy(cur, header, sizeof(header) - 1);
    cur += sizeof(header) - 1;

    for (int num : data) {
        if (cur >= limit) flushBuf();
        auto res = to_chars(cur, base + BUF_SIZE, num);
        cur = res.ptr;
        *cur++ = '\n';
    }
    flushBuf();

    string footer;
    {
        ostringstream oss;
        oss << "CPU Time : " << fixed << setprecision(6) << elapsedSec << "\n";
        oss << "Output Time : " << getFormattedTimeUTC8() << "\n";
        footer = oss.str();
    }
    fwrite(footer.data(), 1, footer.size(), fp);
    fclose(fp);
    return true;
}

int main() {
    string fileName;
    int k, method;

    cout << "請輸入檔案名稱: ";
    cin >> fileName;
    cout << "請輸入要切成幾份: ";
    cin >> k;
    cout << "請輸入方法編號 (方法1, 方法2, 方法3, 方法4): ";
    cin >> method;

    // 處理副檔名：無論使用者輸入 input_1w 或 input_1w.txt 都能正確讀取與命名輸出檔
    string baseName = fileName;
    string inputPath = fileName;
    if (baseName.size() >= 4 && baseName.substr(baseName.size() - 4) == ".txt") {
        baseName = baseName.substr(0, baseName.size() - 4);
    } else {
        inputPath += ".txt";
    }

    vector<int> data;
    if (!readInputFast(inputPath, data)) {
        cerr << "無法開啟檔案: " << inputPath << endl;
        return 1;
    }

    if (data.empty()) {
        cerr << "檔案為空！" << endl;
        return 1;
    }

    // 保護邊界條件
    if (k < 1) k = 1;
    if (static_cast<size_t>(k) > data.size()) k = static_cast<int>(data.size());

    // 開始計時（只計算排序與合併時間，不含讀寫檔 I/O）
    auto startTime = chrono::steady_clock::now();

    switch (method) {
        case 1:
            method1(data);
            break;
        case 2:
            method2(data, k);
            break;
        case 3:
            method3(data, k);
            break;
        case 4:
            method4(data, k);
            break;
        default:
            cerr << "無效的方法編號！" << endl;
            return 1;
    }

    auto endTime = chrono::steady_clock::now();
    chrono::duration<double> elapsed = endTime - startTime;

    // 輸出結果
    string outputPath = baseName + "_output" + to_string(method) + ".txt";
    if (!writeOutputFast(outputPath, data, elapsed.count())) {
        cerr << "無法建立輸出檔案: " << outputPath << endl;
        return 1;
    }

    cout << "完成！輸出至 " << outputPath << " (耗時: " << fixed << setprecision(6) << elapsed.count() << " 秒)" << endl;
    return 0;
}
