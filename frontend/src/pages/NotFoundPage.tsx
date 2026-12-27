import { Compass } from "lucide-react";
import { useNavigate } from "react-router-dom";
import { AppLayout } from "@/components/layout/AppLayout";
import { Button } from "@/components/ui/Button";
import { EmptyState } from "@/components/ui/EmptyState";

export function NotFoundPage() {
  const navigate = useNavigate();

  return (
    <AppLayout
      title="Page Not Found"
      subtitle="The requested route does not exist in RetrieveIQ."
    >
      <div className="py-8">
        <EmptyState
          icon={<Compass className="h-5 w-5 text-indigo-600" aria-hidden="true" />}
          title="404 — Route not found"
          description="Use the sidebar or return to the Research Assistant to continue."
          action={
            <Button variant="primary" onClick={() => navigate("/chat")}>
              Go to Research Assistant
            </Button>
          }
        />
      </div>
    </AppLayout>
  );
}
