import { NavLink } from "react-router-dom";
import CompletedCourses from "./CompletedCourses";
import { useApp } from "../lib/AppContext";
import styles from "./Sidebar.module.css";

type NavItem = { to: string; label: string; end?: boolean };

const NAV_ITEMS: NavItem[] = [
  { to: "/", label: "Chat", end: true },
  { to: "/compare", label: "Compare" },
  { to: "/recommend", label: "Recommend" },
];

export default function Sidebar() {
  const { meta } = useApp();
  return (
    <aside className={styles.sidebar}>
      <div className={styles.brand}>
        <div className={styles.brandMark} />
        <div>
          <div className={styles.brandTitle}>IlliniGuide</div>
          <div className={styles.brandSubtitle}>UIUC ECE/CS courses</div>
        </div>
      </div>

      <nav className={styles.nav} aria-label="Main">
        {NAV_ITEMS.map((item) => (
          <NavLink
            key={item.to}
            to={item.to}
            end={item.end}
            className={({ isActive }) =>
              isActive ? `${styles.link} ${styles.linkActive}` : styles.link
            }
          >
            <span className={styles.linkBar} aria-hidden />
            {item.label}
          </NavLink>
        ))}
      </nav>

      <CompletedCourses />

      <div className={styles.footer}>
        {meta?.catalog_term && (
          <p>
            {meta.course_count} courses, {meta.catalog_term} catalog.
          </p>
        )}
        <p>
          Unofficial student project. Not affiliated with the University of
          Illinois. Confirm decisions with your advisor.
        </p>
      </div>
    </aside>
  );
}
