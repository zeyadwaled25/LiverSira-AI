export default function Logo({ size = 28 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 32 32" aria-hidden="true">
      <rect width="32" height="32" rx="8" fill="var(--brand)" />
      <path d="M7 18c0-6 6-10 13-9 4 .5 6 3 5 6-1 4-6 7-11 8-4 .7-7-1-7-5z" fill="#ccfbf1" />
    </svg>
  );
}
