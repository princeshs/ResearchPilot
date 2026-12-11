interface LogoProps {
  size?: number;
}

export function Logo({ size = 32 }: LogoProps) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 36 36"
      fill="none"
      aria-hidden="true"
      className="shrink-0"
    >
      <rect width="36" height="36" rx="9" fill="#0B0F19" className="dark:fill-[#172033]" />
      <rect
        x="0.5"
        y="0.5"
        width="35"
        height="35"
        rx="8.5"
        stroke="#1E293B"
        strokeOpacity="0.8"
      />
      <path
        d="M10 25V11h8.2c3.3 0 5.5 1.8 5.5 4.7 0 2.1-1.2 3.7-3.2 4.3L25 25h-4.1l-4-4.5h-3.1V25H10Zm3.8-7.5h4c1.3 0 2.1-.6 2.1-1.7 0-1.1-.8-1.7-2.1-1.7h-4v3.4Z"
        fill="#F1F5F9"
      />
      <circle cx="27" cy="11" r="3" fill="#14B8A6" />
      <circle cx="27" cy="25" r="2.2" fill="#6366F1" />
    </svg>
  );
}

